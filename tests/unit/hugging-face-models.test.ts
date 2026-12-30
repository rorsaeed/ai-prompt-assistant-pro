import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  HUB_CARD_EXTRA_BYTES,
  HUB_QUERY_MAX_CHARS,
  hubCardFit,
  hubIsOtherPurpose,
  hubLicence,
  hubQuantisation,
  hubQueryWords,
  hubRecordPin,
  parseHubRecord,
  planHubRepository,
  type HubFile,
  type HubRecord
} from '@shared/hugging-face-models'

/** what the app makes of a repository, held to Hugging Face's own recorded answers. */

interface Recording {
  readonly name: string
  readonly response: { readonly body: unknown }
}
const recordings = (
  JSON.parse(readFileSync(join(__dirname, '../fixtures/local-enhancer/hugging-face-search.json'), 'utf8')) as { recordings: Recording[] }
).recordings
function recorded<T>(name: string): T {
  const found = recordings.find((one) => one.name === name)
  if (found === undefined) throw new Error(`no recording ${name}`)
  return found.response.body as T
}
interface Siblings {
  readonly siblings: { rfilename: string; size: number; lfs?: { sha256: string } }[]
}
function filesOf(name: string): HubFile[] {
  return recorded<Siblings>(name).siblings.map((one) => ({ path: one.rfilename, size: one.size, sha256: one.lfs?.sha256 ?? null }))
}
const GB = 1024 ** 3
const hash = (digit: string): string => digit.repeat(64)
const file = (path: string, size = 100, sha256: string | null = hash('a')): HubFile => ({ path, size, sha256 })

describe('the words a search sends', () => {
  it('keeps what was typed, in one line', () => {
    expect(hubQueryWords('  qwen3   8b\ninstruct ')).toBe('qwen3 8b instruct')
    expect(hubQueryWords('unsloth/Qwen3')).toBe('unsloth/Qwen3')
    expect(hubQueryWords('   ')).toBeNull()
    expect(hubQueryWords('a'.repeat(1000))).toHaveLength(HUB_QUERY_MAX_CHARS)
  })

  it.each([
    'https://huggingface.co/unsloth/Qwen3.8-27B-GGUF',
    'https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main?x=1',
    'huggingface.co/unsloth/Qwen3.8-27B-GGUF#files',
    'https://hf.co/unsloth/Qwen3.8-27B-GGUF'
  ])('reads a pasted link as its repository: %s', (link) => {
    expect(hubQueryWords(link)).toBe('unsloth/Qwen3.8-27B-GGUF')
  })
})

describe('what a repository is for', () => {
  it('leaves out images and speech, and keeps every language model of the recorded searches', () => {
    const rows = recorded<{ id: string; pipeline_tag?: string }[]>('search-downloads')
    expect(rows.filter((row) => hubIsOtherPurpose(row.pipeline_tag)).map((row) => row.id)).toEqual(['handy-computer/Qwen3-ASR-1.7B-gguf'])
    const images = recorded<{ id: string; pipeline_tag?: string }[]>('search-images').filter((row) => !hubIsOtherPurpose(row.pipeline_tag))
    // Tagged as a language model, or not tagged: the header decides.
    expect(images.map((row) => row.id)).toEqual([
      'bartowski/j4n4_Flux-35B-A3B-CyberAgent-GGUF',
      'AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF',
      'YarvixPA/FLUX.1-Fill-dev-GGUF'
    ])
  })

  it('never hides one for having no tag', () => {
    expect(hubIsOtherPurpose(undefined)).toBe(false)
    expect(hubIsOtherPurpose(null)).toBe(false)
  })

  it('reads the licence from the tags, or none', () => {
    expect(hubLicence(['gguf', 'license:apache-2.0'])).toBe('apache-2.0')
    expect(hubLicence(['gguf'])).toBeNull()
    expect(hubLicence(['license:\u202emit\n'])).toBe('mit')
  })
})

describe('the models of a repository', () => {
  it('sorts a repository with parts, a draft, an importance matrix and projectors', () => {
    const plan = planHubRepository(filesOf('repository-split'))
    expect(plan.leftOut).toBe(0)
    expect(plan.projectors.map((one) => one.path)).toEqual(['mmproj-BF16.gguf', 'mmproj-F16.gguf'])
    expect(plan.choices).toHaveLength(26)
    expect(plan.choices[0]).toMatchObject({ quantisation: 'UD-IQ1_S', bytes: 6192222208 })
    const split = plan.choices.at(-1)
    expect(split).toMatchObject({
      path: 'BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf',
      name: 'Qwen3.8-27B-BF16',
      quantisation: 'BF16',
      bytes: 49986159616 + 4671576000
    })
    expect(split?.files.map((one) => one.name)).toEqual(['Qwen3.8-27B-BF16-00001-of-00002.gguf', 'Qwen3.8-27B-BF16-00002-of-00002.gguf'])
    expect(plan.choices.some((one) => /mtp|imatrix|mmproj/iu.test(one.path))).toBe(false)
  })

  it.each([
    ['repository-small', 3, 1],
    ['repository-dotted', 24, 0],
    ['repository-folders', 24, 0]
  ])('names every quantisation of %s', (name, choices, projectors) => {
    const plan = planHubRepository(filesOf(name))
    expect(plan.choices).toHaveLength(choices)
    expect(plan.projectors).toHaveLength(projectors)
    expect(plan.choices.every((one) => one.quantisation !== null)).toBe(true)
    expect(new Set(plan.choices.map((one) => one.quantisation)).size).toBe(choices)
    expect(plan.leftOut).toBe(0)
  })

  it.each([
    ['Qwen3-8B.i1-Q4_K_M', 'Q4_K_M'],
    ['Meta-Llama-3.1-8B-Instruct-Q4_0_4_8', 'Q4_0_4_8'],
    ['Meta-Llama-3.1-8B-Instruct-f32', 'f32'],
    ['Qwen3.8-27B-UD-Q4_K_XL', 'UD-Q4_K_XL'],
    ['model_q4_k_m', 'q4_k_m'],
    ['gpt-oss-20b-MXFP4', 'MXFP4'],
    ['Qwen3-8B', null],
    ['some-model-of-mine', null]
  ])('reads the quantisation of %s as %s', (stem, label) => {
    expect(hubQuantisation(stem)).toBe(label)
  })

  it('leaves out what it could not check, and says how many', () => {
    const plan = planHubRepository([
      file('ok-Q4_K_M.gguf'),
      file('no-hash-Q4_K_M.gguf', 100, null),
      file('half-Q8_0-00001-of-00002.gguf'),
      file('has a space.gguf'),
      file('نموذج.gguf'),
      file('../up.gguf'),
      file('nul.gguf'),
      file('q4/COM1.gguf'),
      file('mmproj-no-hash.gguf', 100, null),
      file('README.md', 10, null)
    ])
    expect(plan.choices.map((one) => one.path)).toEqual(['ok-Q4_K_M.gguf'])
    expect(plan.projectors).toEqual([])
    expect(plan.leftOut).toBe(8)
  })

  it('never offers a set with a part too many, or a part with no sha256', () => {
    expect(planHubRepository([file('m-00001-of-00002.gguf'), file('m-00002-of-00002.gguf', 1, null)]).choices).toEqual([])
    expect(
      planHubRepository([file('m-00001-of-00002.gguf'), file('m-00002-of-00002.gguf'), file('m-00003-of-00002.gguf')]).choices
    ).toEqual([])
    expect(planHubRepository([file('m-00000-of-00000.gguf')]).choices).toEqual([])
  })

  it('takes a side file by its place or its name, and never a model that only mentions one', () => {
    const plan = planHubRepository([
      file('MTP/x-Q4_0.gguf'),
      file('mtp-x-Q4_0.gguf'),
      file('x-draft-Q4_0.gguf'),
      file('lora/x.gguf'),
      file('x-LoRA.gguf'),
      file('imatrix_unsloth.gguf'),
      file('x-noMTP-IQ2_M.gguf'),
      file('x-MTP-abliterated-Q4_K_M.gguf'),
      file('x-lora-merged-Q4_K_M.gguf'),
      file('Foo-8B-imatrix-Q4_K_M.gguf'),
      file('Foo.imatrix.gguf'),
      file('eagle-7b.Q4_K_M.gguf')
    ])
    expect(plan.choices.map((one) => one.path).sort()).toEqual([
      'Foo-8B-imatrix-Q4_K_M.gguf',
      'eagle-7b.Q4_K_M.gguf',
      'x-MTP-abliterated-Q4_K_M.gguf',
      'x-lora-merged-Q4_K_M.gguf',
      'x-noMTP-IQ2_M.gguf'
    ])
    expect(plan.leftOut).toBe(0)
  })
})

describe('the guess at the card', () => {
  const card = (gb: number | null, processor = false) => ({ processor, bytes: gb === null ? null : gb * GB })

  it('is a range around the measured cost, and never says a model cannot run', () => {
    expect(hubCardFit(10 * GB, card(24))).toBe('fits')
    expect(hubCardFit(20 * GB, card(24))).toBe('tight')
    expect(hubCardFit(23 * GB, card(24))).toBe('larger')
    expect(hubCardFit(24 * GB - HUB_CARD_EXTRA_BYTES.most, card(24))).toBe('fits')
    expect(hubCardFit(24 * GB - HUB_CARD_EXTRA_BYTES.least, card(24))).toBe('tight')
  })

  it('claims nothing about a card it cannot read or does not use', () => {
    expect(hubCardFit(1, card(null))).toBe('unknown')
    expect(hubCardFit(1, card(0))).toBe('unknown')
    expect(hubCardFit(1, card(24, true))).toBe('processor')
  })
})

describe("a choice's record", () => {
  const record: HubRecord = {
    schema: 1,
    repository: 'owner/name',
    revision: 'b'.repeat(40),
    name: 'model',
    quantisation: 'Q4_K_M',
    licence: null,
    files: [
      { role: 'model', path: 'Q4/m-00001-of-00002.gguf', name: 'm-00001-of-00002.gguf', size: 5, sha256: hash('a') },
      { role: 'model', path: 'Q4/m-00002-of-00002.gguf', name: 'm-00002-of-00002.gguf', size: 6, sha256: hash('b') },
      { role: 'mmproj', path: 'mmproj-F16.gguf', name: 'mmproj-F16.gguf', size: 7, sha256: hash('c') }
    ]
  }
  const read = (change: Record<string, unknown>): HubRecord | null => parseHubRecord(JSON.stringify({ ...record, ...change }))
  const [first, second, projector] = record.files

  it('is read back as it was written', () => {
    expect(read({})).toEqual(record)
    expect(hubRecordPin(record, record.files[0]!)).toMatchObject({ repository: 'owner/name', revision: 'b'.repeat(40), path: 'Q4/m-00001-of-00002.gguf' })
  })

  it.each([
    ['another schema', { schema: 2 }],
    ['a name with a line break', { name: 'x\nown:1111111111111111: evil' }],
    ['a licence with a hidden mark', { licence: 'mit\u202e' }],
    ['a moving revision', { revision: 'main' }],
    ['no repository', { repository: '../x' }],
    ['no file', { files: [] }],
    ['a projector alone', { files: [projector] }],
    ['two projectors', { files: [first, second, projector, { ...projector, path: 'mmproj-B.gguf', name: 'mmproj-B.gguf' }] }],
    ['parts out of order', { files: [second, first] }],
    ['two models that are no set', { files: [{ ...first, path: 'a.gguf', name: 'a.gguf' }, { ...second, path: 'b.gguf', name: 'b.gguf' }] }],
    ['a name that is not its path’s', { files: [{ ...first, name: 'other.gguf' }] }],
    ['a path out of its folder', { files: [{ ...first, path: '../m.gguf', name: 'm.gguf' }] }],
    ['a name with a separator', { files: [{ ...first, path: 'x/..\\m.gguf', name: '..\\m.gguf' }] }],
    ['a sha256 that is none', { files: [{ ...first, sha256: 'x' }] }],
    ['the same name twice', { files: [first, { ...second, path: 'Q8/M-00001-of-00002.gguf', name: 'M-00001-of-00002.gguf' }] }]
  ])('is refused with %s', (_what, change) => {
    expect(read(change)).toBeNull()
  })

  it('is refused when it is not JSON, or too large', () => {
    expect(parseHubRecord('{')).toBeNull()
    expect(parseHubRecord(' '.repeat(300 * 1024))).toBeNull()
  })
})
