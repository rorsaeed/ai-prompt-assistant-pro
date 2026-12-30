import { describe, expect, it } from 'vitest'
import type { LocalEnhancerModelEntryState, LocalEnhancerModelList } from '@shared/ipc'
import { localEnhancerModelBook } from '@shared/local-enhancer-models'
import {
  LOCAL_ENHANCER_AWAY_LABEL,
  LOCAL_ENHANCER_HERE_LABEL,
  localEnhancerModelOptions,
  localModelAwayLabel,
  localModelFoldLabel,
  localModelRuns,
  localModelState,
  type LocalModelKnowledge
} from '@/components/local-enhancer/local-enhancer-model-list'
import { localEnhancerCatalogNamesIn } from '@/stores/local-enhancer-models'
import { bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * which Built-in AI · Text models a picker shows as on this computer, what it folds away, and the mark of each.
 * A mark is never a guess: nothing is said while neither the model list nor the install state was read.
 */

const CATALOG = localEnhancerModelBook(bundledLocalEnhancerCatalog()).models
const HERE = 'qwen35_4b_abliterated'
const AWAY = 'gemma4_e4b'
const MOVING = 'gemma4_e2b_qat'
const MINE = 'own:1111111111111111'
const IDLE: LocalModelKnowledge['status'] = { state: 'idle', loadedModelId: null }

function ownFile(id: string): LocalEnhancerModelList['own']['files'][number] {
  return {
    id,
    name: 'Lantern 4B (mine)',
    fileName: 'lantern-4b.gguf',
    folderId: 'bbbbbbbbbbbbbbbb',
    folderKind: 'added',
    bytes: 1,
    parts: 1,
    architecture: null,
    quantisation: null,
    trainedContext: 32_768,
    contextLength: 32_768,
    projector: false,
    pairing: 'none',
    thinkingSwitch: false,
    inUse: false,
    confirmed: null
  }
}

function view(entries: Readonly<Record<string, Partial<LocalEnhancerModelEntryState>>>, own: readonly string[] = []): LocalEnhancerModelList {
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
    own: { walking: false, walkedAt: 1, files: own.map(ownFile), folders: [], lmStudio: false },
    freeBytes: null,
    llamaBuild: 'b13677',
    deleting: null,
    waiting: [],
    catalog: { revision: 1, }
  }
}

const known = (entries: Parameters<typeof view>[0], status = IDLE): LocalModelKnowledge => ({ view: view(entries, [MINE]), downloadedIds: null, engineInstalled: true, status })
const rows = [...CATALOG.map((model) => ({ id: model.id })), { id: MINE }]
const ids = (items: readonly { readonly row: { readonly id: string } }[]): string[] => items.map(({ row }) => row.id)

describe('the mark of a model', () => {
  const mark = (entry: Partial<LocalEnhancerModelEntryState>, id = AWAY): [string, string] | null => {
    const state = localModelState(id, CATALOG, known({ [id]: entry }))
    return state === null ? null : [state.kind, state.text]
  }

  it('says where its files are', () => {
    const size = CATALOG.find((model) => model.id === AWAY)!.totalBytes
    expect(mark({ state: 'downloaded' })).toEqual(['here', 'Ready'])
    expect(mark({ state: 'missing' })).toEqual(['away', '5.9 GB'])
    expect(mark({ state: 'downloading', receivedBytes: size * 0.42 })).toEqual(['downloading', '42%'])
    expect(mark({ state: 'downloading', receivedBytes: size })).toEqual(['downloading', '99%'])
    // Resumed: nothing is reported until the server answers, and most of it is on the disk.
    expect(mark({ state: 'downloading', receivedBytes: 0, bytesOnDisk: size * 0.66 })).toEqual(['downloading', '66%'])
    expect(mark({ state: 'downloading', checking: true })).toEqual(['downloading', 'Checking'])
    expect(mark({ state: 'waiting' })).toEqual(['waiting', 'Waiting'])
    expect(mark({ state: 'partial' })).toEqual(['partial', 'A file is missing'])
    expect(mark({ state: 'missing', failure: 'The drive is full.' })).toEqual(['failed', 'Download failed'])
    // Its small files arrived, and its large one did not: MAIN calls that partial, and it failed all the same.
    expect(mark({ state: 'partial', filesOnDisk: 6, failure: 'The drive is full.' })).toEqual(['failed', 'Download failed'])
    // Cancelled halfway: what arrived is kept, and it is not a model that was never begun.
    expect(mark({ state: 'missing', bytesOnDisk: size * 0.66 })).toEqual(['partial', 'Stopped at 66%'])
    expect(mark({ state: 'missing', bytesOnDisk: 1 })).toEqual(['partial', 'Stopped at 1%'])
    // A first message's load fetches it outside the list's queue: neither stopped nor failed.
    expect(mark({ state: 'missing', bytesOnDisk: size * 0.66, inUse: true })).toEqual(['downloading', 'Loading'])
    expect(mark({ state: 'missing', failure: 'The drive is full.', inUse: true })).toEqual(['downloading', 'Loading'])
  })

  it('never calls a model ready that the engine in use is too old for', () => {
    expect(mark({ state: 'downloaded', needsBuild: 'b13677' })).toEqual(['blocked', 'Needs a newer engine'])
  })

  it('says which one is in memory, by the server and not by the list', () => {
    const entries = { [HERE]: { state: 'downloaded' as const, inUse: true } }
    expect(localModelState(HERE, CATALOG, known(entries, { state: 'running', loadedModelId: HERE }))?.kind).toBe('loaded')
    expect(localModelState(HERE, CATALOG, known(entries))?.kind).toBe('here')
    expect(localModelState(HERE, CATALOG, known(entries, { state: 'preparing', loadedModelId: HERE }))?.kind).toBe('here')
  })

  it('counts one of the user’s own files as here, and says nothing of an id nobody lists', () => {
    expect(localModelState(MINE, CATALOG, known({}))?.kind).toBe('here')
    expect(localModelState('not_a_model', CATALOG, known({}))).toBeNull()
  })

  it('goes by the install state until the list is read, and says nothing before either is', () => {
    const before = (downloadedIds: readonly string[] | null): LocalModelKnowledge => ({ view: null, downloadedIds, engineInstalled: true, status: IDLE })
    expect(localModelState(HERE, CATALOG, before([HERE]))?.kind).toBe('here')
    expect(localModelState(AWAY, CATALOG, before([HERE]))?.kind).toBe('away')
    expect(localModelState(AWAY, CATALOG, before(null))).toBeNull()
  })

  it('is not ready while the engine it runs on is not installed', () => {
    const without = { ...known({ [HERE]: { state: 'downloaded' } }), engineInstalled: false }
    expect(localModelState(HERE, CATALOG, without)).toMatchObject({ kind: 'blocked', text: 'Needs the engine' })
    expect(localModelState(MINE, CATALOG, without)).toMatchObject({ kind: 'blocked', text: 'Needs the engine' })
    // Not read yet is not "not installed".
    expect(localModelState(HERE, CATALOG, { ...without, engineInstalled: null })?.kind).toBe('here')
  })

  it('says a model that can no longer be downloaded is not offered, never its size', () => {
    const retired = CATALOG.map((model) => (model.id === AWAY ? { ...model, downloadable: false } : model))
    expect(localModelState(AWAY, retired, known({}))).toMatchObject({ kind: 'unavailable', text: 'Not offered any more' })
    const runs = localModelRuns(rows, retired, known({}), [AWAY])!
    expect(localModelAwayLabel(runs.shown)).toBe('Not on this computer')
    expect(localModelFoldLabel(runs.folded)).toBe('17 more to download')
    expect(localModelFoldLabel(localModelRuns(rows, retired, known({}), [])!.folded)).toBe('18 more not on this computer')
  })
})

describe('the two groups', () => {
  it('puts what is here first, keeps what is chosen or under way in view and folds the rest', () => {
    const runs = localModelRuns(rows, CATALOG, known({ [HERE]: { state: 'downloaded' }, [MOVING]: { state: 'downloading' } }), [AWAY])!
    expect(ids(runs.here)).toEqual([HERE, MINE])
    expect(ids(runs.shown)).toEqual([AWAY, MOVING])
    expect(runs.folded).toHaveLength(rows.length - 4)
    expect([...ids(runs.here), ...ids(runs.shown), ...ids(runs.folded)].sort()).toEqual(rows.map((row) => row.id).sort())
    expect(localModelFoldLabel(runs.folded)).toBe('15 more to download')
  })

  it('keeps a download that stopped halfway in view', () => {
    const runs = localModelRuns(rows, CATALOG, known({ [MOVING]: { state: 'missing', bytesOnDisk: 1_000_000_000 } }), [])!
    expect(ids(runs.shown)).toEqual([MOVING])
  })

  it('lists the user’s own files after those from Hugging Face, whatever order they come in', () => {
    const hub = 'own:2222222222222222'
    const both = known({ [HERE]: { state: 'downloaded' } })
    const files = [ownFile(MINE), { ...ownFile(hub), folderKind: 'downloaded' as const }]
    const withHub = { ...both, view: { ...both.view!, own: { ...both.view!.own, files } } }
    expect(ids(localModelRuns([...rows, { id: hub }], CATALOG, withHub, [])!.here)).toEqual([HERE, hub, MINE])
    // The place's own order is applied after it.
    const chosenFirst = (given: readonly { id: string }[]): { id: string }[] => [...given].sort((a, b) => Number(b.id === MINE) - Number(a.id === MINE))
    expect(ids(localModelRuns([...rows, { id: hub }], CATALOG, withHub, [], chosenFirst)!.here)).toEqual([MINE, HERE, hub])
  })

  it('keeps every model that is not here in one order too, whatever is chosen', () => {
    const order = (chosen: string[]): string[] => ids(localModelRuns(rows, CATALOG, known({ [MOVING]: { state: 'waiting' } }), chosen)!.others)
    expect(order(['gpt_oss_20b'])).toEqual(order([]))
  })

  it('leaves out an own file MAIN no longer lists, once the folders were read', () => {
    const gone = { view: view({}), downloadedIds: [MINE], engineInstalled: true, status: IDLE }
    expect(ids(localModelRuns(rows, CATALOG, gone, [MINE])!.here)).toEqual([])
    expect(ids(localModelRuns(rows, CATALOG, gone, [MINE])!.others)).not.toContain(MINE)
    const walking = { ...gone, view: { ...gone.view, own: { ...gone.view.own, walkedAt: null } } }
    expect(ids(localModelRuns(rows, CATALOG, walking, [MINE])!.here)).toEqual([MINE])
  })

  it('is not drawn while nothing says what is here', () => {
    expect(localModelRuns(rows, CATALOG, { view: null, downloadedIds: null, engineInstalled: null, status: IDLE }, [])).toBeNull()
  })

  it('lists the older models after the others', () => {
    const runs = localModelRuns(rows, CATALOG, known({}), [])!
    expect(CATALOG[0]?.status).toBe('older')
    expect(ids(runs.folded).at(-1)).toBe(CATALOG[0]?.id)
    expect(localEnhancerModelOptions(CATALOG, []).at(-1)?.value).toBe(CATALOG[0]?.id)
  })

  it('says all was read only once the user’s folders were too', () => {
    const read = known({})
    expect(localModelRuns(rows, CATALOG, read, [])?.allRead).toBe(true)
    const walking = { ...read, view: { ...read.view!, own: { ...read.view!.own, walkedAt: null } } }
    expect(localModelRuns(rows, CATALOG, walking, [])?.allRead).toBe(false)
    expect(localModelRuns(rows, CATALOG, { view: null, downloadedIds: [], engineInstalled: null, status: IDLE }, [])?.allRead).toBe(false)
  })

  it('keeps a row the app does not know, folded with the others', () => {
    const runs = localModelRuns([{ id: 'not_a_model' }], CATALOG, known({}), [])!
    expect(runs.folded).toEqual([{ row: { id: 'not_a_model' }, state: null }])
  })
})

describe('the model choice of the settings dialog', () => {
  it('has the same two groups, and the catalogue’s own until what is here is known', () => {
    const options = localEnhancerModelOptions(CATALOG, [HERE])
    expect(options[0]).toEqual({ value: HERE, label: 'Qwen3.5-4B Abliterated', group: LOCAL_ENHANCER_HERE_LABEL })
    expect(new Set(options.slice(1).map((option) => option.group))).toEqual(new Set([LOCAL_ENHANCER_AWAY_LABEL]))
    expect(options.find((option) => option.value === AWAY)).toMatchObject({ badge: '5.9 GB', hint: 'It downloads before the first message' })
    expect(options).toHaveLength(CATALOG.length)
    const unread = localEnhancerModelOptions(CATALOG, null)
    expect(new Set(unread.map((option) => option.group))).toEqual(new Set(['Newer models', 'Older models']))
    expect(unread.every((option) => option.badge === undefined && option.hint === undefined)).toBe(true)
  })
})

describe('a catalogue id in a text', () => {
  const named = (text: string): string => localEnhancerCatalogNamesIn(text, CATALOG)

  it('is read as the model’s name, the longest id first', () => {
    expect(named('gemma4_e4b')).toBe('Gemma 4 E4B')
    expect(named('gemma4_e4b_uncensored (JSON)')).toBe('Gemma 4 E4B Uncensored (JSON)')
    expect(named('Built-in AI · Text · gemma4_e4b  +1')).toBe('Built-in AI · Text · Gemma 4 E4B  +1')
    expect(named('gemma4_e4b, gpt_oss_20b.')).toBe('Gemma 4 E4B, gpt-oss 20B.')
  })

  it('is left alone inside a path, a file’s name, an address or a longer word', () => {
    for (const text of ['models/gemma4_e4b/config.json', 'gemma4_e4b.gguf', 'D:\\models\\gemma4_e4b', 'my_gemma4_e4b', 'gemma4_e4b-lora', 'gemma4:e4b']) {
      expect(named(text)).toBe(text)
    }
  })
})
