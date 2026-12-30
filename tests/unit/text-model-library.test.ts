import { describe, expect, it } from 'vitest'
import type { LocalEnhancerHubDownload, LocalEnhancerModelEntryState, LocalEnhancerModelList } from '@shared/ipc'
import { localEnhancerModelBook, type LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import type { LocalModelKnowledge } from '@/components/local-enhancer/local-enhancer-model-list'
import {
  findTextModels,
  NO_TEXT_MODEL_FILTERS,
  textDownloadNews,
  textModelFacets,
  textModelFit,
  textModelFitWords,
  textModelLine,
  textModelMark,
  textModelMarks,
  textModelMatches,
  textModels,
  textModelsCountLine,
  toggleTextModelFilter,
  type TextModel,
  type TextModelFilters,
  type TextModelSort
} from '@/components/local-enhancer/text-model-library'
import { bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * Built-in AI · Text's model window as pure rules: every text model in one list, searched whatever the spelling,
 * filtered and ordered, and the guess at the graphics card, which is always an estimate.
 */

const GB = 1024 ** 3
const CATALOG = localEnhancerModelBook(bundledLocalEnhancerCatalog()).models
const IDLE: LocalModelKnowledge['status'] = { state: 'idle', loadedModelId: null }
const LANTERN = 'own:1111111111111111'
const BEACON = 'own:2222222222222222'
const HERE = 'qwen35_4b_abliterated'
const AWAY = 'gemma4_e4b'

type OwnFile = LocalEnhancerModelList['own']['files'][number]
function ownFile(overrides: Partial<OwnFile> = {}): OwnFile {
  return {
    id: LANTERN,
    name: 'Lantern 4B (mine)',
    fileName: 'lantern-4b.gguf',
    folderId: 'bbbbbbbbbbbbbbbb',
    folderKind: 'added',
    bytes: 2 * GB,
    parts: 1,
    architecture: 'qwen3',
    quantisation: 'Q4_K_M',
    trainedContext: 32_768,
    contextLength: 32_768,
    projector: false,
    pairing: 'none',
    thinkingSwitch: true,
    inUse: false,
    confirmed: null,
    ...overrides
  }
}

function hubDownload(overrides: Partial<LocalEnhancerHubDownload> = {}): LocalEnhancerHubDownload {
  return {
    id: BEACON,
    repository: 'lamps/Beacon-GGUF',
    name: 'beacon-9b-Q4_K_M',
    quantisation: 'Q4_K_M',
    licence: 'apache-2.0',
    totalBytes: 5 * GB,
    parts: 1,
    projector: true,
    state: 'downloading',
    receivedBytes: GB,
    checking: false,
    bytesOnDisk: GB,
    missingBytes: 4 * GB,
    filesOnDisk: 0,
    files: 1,
    fits: true,
    inUse: false,
    failure: null,
    problem: null,
    ...overrides
  }
}

function viewOf(
  entries: Readonly<Record<string, Partial<LocalEnhancerModelEntryState>>> = {},
  overrides: Partial<LocalEnhancerModelList> & { files?: readonly OwnFile[] } = {}
): LocalEnhancerModelList {
  const { files = [], ...rest } = overrides
  return {
    entries: CATALOG.map((model) => ({
      id: model.id,
      state: 'missing',
      receivedBytes: 0,
      checking: false,
      bytesOnDisk: 0,
      missingBytes: model.totalBytes,
      filesOnDisk: 0,
      files: 2,
      fits: true,
      needsBuild: null,
      inUse: false,
      failure: null,
      ...entries[model.id]
    })),
    hub: [],
    own: { walking: false, walkedAt: 1, files: [...files], folders: [], lmStudio: false },
    freeBytes: null,
    llamaBuild: 'b13677',
    deleting: null,
    waiting: [],
    catalog: { revision: 1, },
    ...rest
  }
}

const read = (view: LocalEnhancerModelList | null, status = IDLE): TextModel[] =>
  textModels(CATALOG, { view, downloadedIds: null, engineInstalled: true, status })
const byId = (models: readonly TextModel[], id: string): TextModel => {
  const model = models.find((candidate) => candidate.id === id)
  if (model === undefined) throw new Error(`${id} is not listed`)
  return model
}
const find = (
  models: readonly TextModel[],
  view: LocalEnhancerModelList,
  wanted: { query?: string; filters?: Partial<TextModelFilters>; sort?: TextModelSort; keep?: string | null } = {}
): [string, string[]][] =>
  findTextModels(models, view, {
    query: wanted.query ?? '',
    filters: { ...NO_TEXT_MODEL_FILTERS, ...wanted.filters },
    sort: wanted.sort ?? 'suggested',
    keep: wanted.keep ?? null
  }).map((group) => [group.id, group.models.map((model) => model.id)])

describe('the models of the list', () => {
  it('lists the catalogue, what came from Hugging Face and the user’s files once each', () => {
    // A complete one from Hugging Face is in MAIN's list of files too: it is still one model.
    const arrived = hubDownload({ state: 'downloaded', bytesOnDisk: 5 * GB, missingBytes: 0 })
    const models = read(
      viewOf({}, { hub: [arrived], files: [ownFile(), ownFile({ id: BEACON, name: 'beacon', folderKind: 'downloaded', projector: true })] })
    )
    expect(models.map((model) => model.id)).toEqual([...CATALOG.map((model) => model.id), BEACON, LANTERN])
    expect(byId(models, BEACON)).toMatchObject({ source: 'hub', place: 'here', contextLength: 32_768, abilities: ['images', 'thinking'] })
    expect(byId(models, LANTERN)).toMatchObject({ source: 'own', place: 'here', abilities: ['thinking'] })
  })

  it('lists nothing before the view is read, and no model the view does not name', () => {
    expect(read(null)).toEqual([])
    const view = viewOf()
    expect(read({ ...view, entries: view.entries.filter((entry) => entry.id !== AWAY) }).some((model) => model.id === AWAY)).toBe(false)
  })

  it('says where each one stands, a download from Hugging Face too', () => {
    const at = (download: Partial<LocalEnhancerHubDownload>, status = IDLE): string[] => {
      const model = byId(read(viewOf({}, { hub: [hubDownload(download)] }), status), BEACON)
      return [model.place, model.state.text]
    }
    expect(at({})).toEqual(['unfinished', '20%'])
    expect(at({ checking: true })).toEqual(['unfinished', 'Checking'])
    expect(at({ state: 'waiting' })).toEqual(['unfinished', 'Waiting'])
    expect(at({ state: 'missing' })).toEqual(['unfinished', 'Stopped at 20%'])
    expect(at({ state: 'missing', failure: 'The drive is full.' })).toEqual(['unfinished', 'Download failed'])
    expect(at({ state: 'downloaded' })).toEqual(['here', 'Ready'])
    expect(at({ state: 'downloaded', problem: 'Its file is no model to chat with.' })).toEqual(['here', 'Cannot be used'])
    expect(at({ state: 'downloaded' }, { state: 'running', loadedModelId: BEACON })).toEqual(['here', 'Loaded'])
  })

  it('writes one line of facts, and the words at the end of the row', () => {
    const models = read(viewOf({ [HERE]: { state: 'downloaded' } }, { hub: [hubDownload()], files: [ownFile()] }))
    expect(textModelLine(byId(models, LANTERN))).toBe('Your file · 2 GB · 32,768 tokens · Thinking')
    // Its context is in its header, which is read once all of it is here.
    expect(textModelLine(byId(models, BEACON))).toBe('From Hugging Face · 5 GB · Images')
    expect(textModelLine(byId(models, AWAY))).toMatch(/^5\.9 GB · [\d,]+ tokens · Images/)
    expect(textModelMark(byId(models, AWAY))).toBe('Not downloaded')
    expect(textModelMark(byId(models, HERE))).toBe('Ready')
  })

  it('never says "Text only" of a file whose header was not read, or that hears', () => {
    const line = (hub: Partial<LocalEnhancerHubDownload>, files: readonly OwnFile[] = []): string => {
      const model = byId(read(viewOf({}, { hub: [hubDownload(hub)], files })), BEACON)
      expect(textModelMatches(model, 'text only', NO_TEXT_MODEL_FILTERS)).toBe(textModelLine(model).endsWith('Text only'))
      return textModelLine(model)
    }
    expect(line({ projector: false })).toBe('From Hugging Face · 5 GB')
    expect(line({ projector: false, state: 'missing', failure: 'The drive is full.' })).toBe('From Hugging Face · 5 GB')
    const arrived = ownFile({ id: BEACON, folderKind: 'downloaded', thinkingSwitch: false })
    expect(line({ projector: false, state: 'downloaded' }, [arrived])).toBe('From Hugging Face · 5 GB · 32,768 tokens · Text only')
    const hears = ownFile({ thinkingSwitch: false, confirmed: { contextLength: 32_768, vision: false, audio: true, picturesOff: false } })
    expect(textModelLine(byId(read(viewOf({}, { files: [hears] })), LANTERN))).toBe('Your file · 2 GB · 32,768 tokens · Hears audio')
  })
})

describe('what a screen reader hears of the downloads', () => {
  const at = (entry: Partial<LocalEnhancerModelEntryState>, other: Partial<LocalEnhancerModelEntryState> = {}): TextModel[] =>
    read(viewOf({ [AWAY]: entry, [HERE]: other }))
  const name = byId(at({}), AWAY).name

  it('is each one that ended, well or not, and nothing of one the user cancelled', () => {
    expect(textDownloadNews(at({ state: 'downloading' }), at({ state: 'downloaded' }))).toBe(`${name} is downloaded.`)
    expect(textDownloadNews(at({ state: 'waiting' }), at({ failure: 'The drive is full.' }))).toBe(`The download of ${name} failed.`)
    // With its small files here already, as most models that fail are.
    const partly = at({ state: 'partial', filesOnDisk: 6, bytesOnDisk: GB, failure: 'The connection dropped.' })
    expect(textDownloadNews(at({ state: 'downloading' }), partly)).toBe(`The download of ${name} failed.`)
    expect(textDownloadNews(at({ state: 'downloading' }), at({ state: 'partial', filesOnDisk: 6, bytesOnDisk: GB }))).toBeNull()
    expect(textDownloadNews(at({ state: 'downloading' }), at({ bytesOnDisk: GB }))).toBeNull()
    expect(textDownloadNews(at({ state: 'downloading' }), at({ state: 'downloading', receivedBytes: GB }))).toBeNull()
    // The list read for the first time, with what was here already.
    expect(textDownloadNews([], at({ state: 'downloaded' }))).toBeNull()
  })

  it('says the end of one while the next in the queue starts, and clears its words when one starts again', () => {
    const before = at({ state: 'downloading' }, { state: 'waiting' })
    expect(textDownloadNews(before, at({ state: 'downloaded' }, { state: 'downloading' }))).toBe(`${name} is downloaded.`)
    expect(textDownloadNews(at({ state: 'downloaded' }, { state: 'waiting' }), at({ state: 'downloaded' }, { state: 'downloading' }))).toBeNull()
    expect(textDownloadNews(at({ failure: 'The drive is full.' }), at({ state: 'downloading' }))).toBe('')
  })
})

describe('the search', () => {
  const view = viewOf({}, { hub: [hubDownload()], files: [ownFile()] })
  const models = read(view)
  const matching = (query: string): string[] => models.filter((model) => textModelMatches(model, query, NO_TEXT_MODEL_FILTERS)).map((model) => model.id)

  it('finds a name whatever its case, its spaces and its dashes', () => {
    const gemma = models.filter((model) => model.name.toLowerCase().includes('gemma 4')).map((model) => model.id)
    expect(gemma.length).toBeGreaterThan(2)
    expect(matching('GEMMA 4')).toEqual(expect.arrayContaining(gemma))
    expect(matching('gemma4')).toEqual(expect.arrayContaining(gemma))
    expect(matching('beacon 9b')).toEqual([BEACON])
    // Typed as model names are written elsewhere.
    for (const [typed, id] of [
      ['gpt-oss-20b', 'gpt_oss_20b'],
      ['gemma-4-12b', 'gemma4_12b_qat'],
      ['gemma_4', AWAY],
      ['ministral-3-8b', 'ministral3_8b'],
      ['qwen3.8-27b', 'qwen38_27b'],
      ['qwen-3.5', HERE],
      ['beacon-9b-Q4_K_M', BEACON]
    ] as const) {
      expect(matching(typed), typed).toContain(id)
    }
  })

  it('tells one quantisation of a model from another, however the name is written', () => {
    const quantised = (id: string, quantisation: string): OwnFile => ownFile({ id, name: `lantern-9b-${quantisation}`, fileName: `lantern-9b-${quantisation}.gguf`, quantisation })
    const files = [quantised(LANTERN, 'Q4_K_S'), quantised(BEACON, 'Q4_K_M'), quantised('own:3333333333333333', 'Q4_0')]
    const mine = read(viewOf({}, { files })).filter((model) => model.source === 'own')
    const found = (query: string): string[] => mine.filter((model) => textModelMatches(model, query, NO_TEXT_MODEL_FILTERS)).map((model) => model.id)
    expect(found('Q4_K_M')).toEqual([BEACON])
    expect(found('q4-k-s')).toEqual([LANTERN])
    expect(found('Q4_0')).toEqual(['own:3333333333333333'])
    expect(found('lantern-9b-Q4_K_M')).toEqual([BEACON])
    expect(found('lantern_9b q4')).toHaveLength(3)
    // A name's words come one after the other: left out in a joined word, they are not found; apart, they are.
    expect(found('lantern-q4')).toEqual([])
    // A mark alone says nothing.
    expect(found('-')).toHaveLength(3)
  })

  it('finds no word that is put together from two others, and keeps the dot of a number', () => {
    // "for 16 GB cards", "sees pictures and": what is said of a model is found as typed.
    for (const typed of ['r1', 'sand', 'edge', '1.2b', '2.7b', '2.6b']) expect(matching(typed), typed).toEqual([])
    const named = (typed: string): string[] => matching(typed).filter((id) => !byId(models, id).name.includes('3.1'))
    expect(named('3.1').some((id) => ['gemma4_31b_qat', 'ministral3_14b'].includes(id))).toBe(false)
    expect(matching('gemma4')).not.toContain('llama_joycaption_beta_one')
    expect(matching('qwen38')).toContain('qwen38_27b')
    // What somebody types is never a pattern.
    for (const typed of ['.*', '(qat', '[a-z]', 'c++', '\\', '4|5']) expect(() => matching(typed), typed).not.toThrow()
    expect(matching('.*')).toEqual([])
    expect(matching('(qat)').length).toBeGreaterThan(1)
  })

  it('marks in a name what the search found there', () => {
    expect(textModelMarks('gpt-oss 20B', 'gpt-oss-20b')).toBe('gpt-oss 20b')
    expect(textModelMarks('gpt-oss 20B', 'gptoss')).toBe('gpt-oss')
    expect(textModelMarks('Meta Llama 3.1 8B Instruct', 'llama3.1')).toBe('llama 3.1')
    expect(textModelMarks('Phi-3.5-mini-instruct-Q4_K_M', 'q4-k-m')).toBe('q4_k_m')
    expect(textModelMarks('Gemma 4 12B (QAT)', 'gemma 12')).toBe('gemma 12')
    // Found by its quantisation, which its name does not say.
    expect(textModelMarks('Gemma 4 12B (QAT)', 'Q4_K_M')).toBe('')
    expect(textModelMarks('lantern-9b-Q4_K_M', 'Q4_K_M')).toBe('q4_k_m')
  })

  it('finds a model by what it can do, in English and Arabic, and by where it is from', () => {
    const seeing = models.filter((model) => model.abilities.includes('images')).map((model) => model.id)
    for (const words of ['vision', 'pictures', 'صور', 'رؤية']) expect(matching(words)).toEqual(seeing)
    expect(matching('hugging face')).toEqual([BEACON])
    expect(matching('lamps')).toEqual([BEACON])
    expect(matching('lantern-4b.gguf')).toEqual([LANTERN])
    expect(matching('your files qwen3')).toEqual([LANTERN])
  })

  it('needs every word, and finds nothing for what is not there', () => {
    expect(matching('lantern vision')).toEqual([])
    expect(matching('a model that is nowhere')).toEqual([])
    expect(matching('   ')).toHaveLength(models.length)
  })
})

describe('the filters', () => {
  const card = { processor: false, bytes: 12 * GB }
  const view = viewOf({ [HERE]: { state: 'downloaded' }, [AWAY]: { state: 'waiting' } }, { card, hub: [hubDownload()], files: [ownFile()] })
  const models = read(view)
  const facet = (id: string, filters: TextModelFilters = NO_TEXT_MODEL_FILTERS, query = ''): Record<string, number> | null => {
    const found = textModelFacets(models, query, filters).find((each) => each.id === id)
    return found === undefined ? null : Object.fromEntries(found.options.map((option) => [option.value, option.count]))
  }

  it('counts what each option would leave', () => {
    expect(facet('place')).toEqual({ here: 2, unfinished: 2, away: CATALOG.length - 2 })
    expect(facet('source')).toEqual({ app: CATALOG.length, hub: 1, own: 1 })
    expect(facet('source', NO_TEXT_MODEL_FILTERS, 'lantern')).toEqual({ app: 0, hub: 0, own: 1 })
    // Under another filter, and beside an option of its own, which is an "or".
    expect(facet('source', { ...NO_TEXT_MODEL_FILTERS, place: ['here'], source: ['own'] })).toEqual({ app: 1, hub: 0, own: 1 })
  })

  it('asks for every ability ticked, and for any option of the others', () => {
    const both = models.filter((model) => model.abilities.includes('images') && model.abilities.includes('thinking'))
    const filters = { ...NO_TEXT_MODEL_FILTERS, can: ['images', 'thinking'] }
    expect(models.filter((model) => textModelMatches(model, '', filters))).toEqual(both)
    expect(facet('can', { ...NO_TEXT_MODEL_FILTERS, can: ['images'] })?.['thinking']).toBe(both.length)
    const places = { ...NO_TEXT_MODEL_FILTERS, place: ['here', 'unfinished'] }
    expect(models.filter((model) => textModelMatches(model, '', places))).toHaveLength(4)
  })

  it('leaves the card out while its memory is not known, or llama.cpp runs on the processor', () => {
    const fits = facet('fit')
    expect(Object.keys(fits ?? {})).toEqual(['fits', 'tight', 'larger'])
    expect(Object.values(fits ?? {}).reduce((sum, count) => sum + count, 0)).toBe(models.length)
    for (const known of [undefined, { processor: false, bytes: null }, { processor: true, bytes: null }]) {
      const read_ = read(viewOf({}, known === undefined ? {} : { card: known }))
      expect(textModelFacets(read_, '', NO_TEXT_MODEL_FILTERS).map((each) => each.id)).not.toContain('fit')
    }
  })

  it('leaves out a filter that tells nothing apart, unless it is ticked', () => {
    const app = read(viewOf())
    expect(textModelFacets(app, '', NO_TEXT_MODEL_FILTERS).map((each) => each.id)).toEqual(['can'])
    expect(textModelFacets(app, '', { ...NO_TEXT_MODEL_FILTERS, source: ['hub'] }).map((each) => each.id)).toEqual(['can', 'source'])
  })

  it('ticks and unticks', () => {
    const ticked = toggleTextModelFilter(NO_TEXT_MODEL_FILTERS, 'place', 'here', true)
    expect(ticked.place).toEqual(['here'])
    expect(toggleTextModelFilter(ticked, 'place', 'here', true).place).toEqual(['here'])
    expect(toggleTextModelFilter(ticked, 'place', 'here', false)).toEqual(NO_TEXT_MODEL_FILTERS)
  })
})

describe('the order', () => {
  const older = CATALOG.filter((model) => model.status === 'older').map((model) => model.id)
  const waitingFirst = 'gemma4_e2b_qat'

  it('suggests what is here, then what is under way in the queue’s order, then what could be downloaded, the older last', () => {
    const view = viewOf(
      { [HERE]: { state: 'downloaded' }, [AWAY]: { state: 'waiting' }, [waitingFirst]: { state: 'waiting' } },
      { hub: [hubDownload()], files: [ownFile()], waiting: [waitingFirst, AWAY] }
    )
    const groups = Object.fromEntries(find(read(view), view))
    expect(Object.keys(groups)).toEqual(['here', 'unfinished', 'away', 'older'])
    expect(groups['here']).toEqual([HERE, LANTERN])
    expect(groups['unfinished']).toEqual([BEACON, waitingFirst, AWAY])
    expect(groups['older']).toEqual(older.filter((id) => ![HERE, AWAY, waitingFirst].includes(id)))
    expect(Object.values(groups).flat()).toHaveLength(CATALOG.length + 2)
  })

  it('keeps an older model that is here among what is here', () => {
    const [first] = older
    if (first === undefined) throw new Error('the catalogue has no older model')
    const view = viewOf({ [first]: { state: 'downloaded' } })
    expect(Object.fromEntries(find(read(view), view))['here']).toEqual([first])
  })

  it('never puts "To download" over a model that can no longer be downloaded', () => {
    const labels = (catalog: readonly LocalEnhancerCatalogModel[]): (string | undefined)[] => {
      const view = viewOf()
      const listed = textModels(catalog, { view, downloadedIds: null, engineInstalled: true, status: IDLE })
      const groups = findTextModels(listed, view, { query: '', filters: NO_TEXT_MODEL_FILTERS, sort: 'suggested', keep: null })
      return [groups.find((group) => group.id === 'away')?.label]
    }
    expect(labels(CATALOG)).toEqual(['To download'])
    expect(labels(CATALOG.map((model) => (model.id === AWAY ? { ...model, downloadable: false } : model)))).toEqual(['Not on this computer'])
  })

  it('orders by size and by context in one list', () => {
    const view = viewOf({}, { files: [ownFile()] })
    const models = read(view)
    const [[group, bySize] = ['', []]] = find(models, view, { sort: 'smallest' })
    expect(group).toBe('all')
    const sizes = bySize.map((id) => byId(models, id).bytes)
    expect(sizes).toEqual([...sizes].sort((a, b) => a - b))
    const [[, byContext] = ['', []]] = find(models, view, { sort: 'context' })
    const contexts = byContext.map((id) => byId(models, id).contextLength ?? 0)
    expect(contexts).toEqual([...contexts].sort((a, b) => b - a))
  })

  it('keeps the model whose page is open when what was done there takes it out of the filter', () => {
    const view = viewOf({ [AWAY]: { state: 'downloading' } })
    const filters = { place: ['away'] }
    expect(Object.keys(Object.fromEntries(find(read(view), view, { filters })))).not.toContain('unfinished')
    expect(find(read(view), view, { filters, keep: AWAY })[0]).toEqual(['unfinished', [AWAY]])
  })

  it('says how many were found', () => {
    expect(textModelsCountLine(20, 20)).toBe('20 models')
    expect(textModelsCountLine(1, 1)).toBe('1 model')
    expect(textModelsCountLine(3, 20)).toBe('3 of 20 models')
  })
})

describe('the guess at the graphics card', () => {
  const card = { processor: false, bytes: 24 * GB }

  it('goes by the memory a model was measured to take, with what llama.cpp keeps free', () => {
    expect(textModelFit(GB, 23, card)).toBe('fits')
    expect(textModelFit(GB, 23.1, card)).toBe('tight')
    expect(textModelFit(GB, 24, card)).toBe('tight')
    expect(textModelFit(GB, 24.1, card)).toBe('larger')
  })

  it('goes by the size of the files where nothing was measured, and says nothing it does not know', () => {
    expect(textModelFit(5 * GB, null, card)).toBe('fits')
    expect(textModelFit(40 * GB, null, card)).toBe('larger')
    expect(textModelFit(5 * GB, 5, undefined)).toBe('unknown')
    expect(textModelFit(5 * GB, 5, { processor: false, bytes: null })).toBe('unknown')
    expect(textModelFit(5 * GB, 5, { processor: true, bytes: null })).toBe('processor')
  })

  it('is called an estimate, and never says a model cannot run', () => {
    const models = read(viewOf({}, { card }))
    const measured = models.find((model) => model.memoryGb !== null && model.fit === 'fits')
    const guessed = models.find((model) => model.memoryGb === null)
    if (measured === undefined || guessed === undefined) throw new Error('the catalogue has neither')
    expect(textModelFitWords(measured, card)?.line).toContain(`An estimate, from the ${measured.memoryGb} GB it took when it was measured and your card’s 24 GB.`)
    expect(textModelFitWords(guessed, card)?.line).toContain('An estimate, from the size of its files and your card’s 24 GB.')
    for (const model of models) expect(JSON.stringify(textModelFitWords(model, card))).not.toMatch(/cannot|can’t|will not/iu)
    expect(textModelFitWords(guessed, undefined)).toBeNull()
  })
})

it('has a memory measured only for some models of the catalogue: the others are guessed by their size', () => {
  const measured = CATALOG.filter((model: LocalEnhancerCatalogModel) => model.memoryGb !== null)
  expect(measured.length).toBeGreaterThan(0)
  expect(measured.length).toBeLessThan(CATALOG.length)
})
