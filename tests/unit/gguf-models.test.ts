import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { GGUF_READ_LIMITS, readGgufHeader } from '../../src/main/gguf-header'
import {
  GGUF_OWN_FILE_CONTEXT_CAP,
  classifyGguf,
  ggufOwnFileLaunch,
  ggufPlainText,
  ggufSplitPartName,
  ggufSplitSet,
  pairGgufProjectors,
  type GgufFileFacts,
  type GgufFolderFile,
  type GgufHeader,
  type GgufValue
} from '../../src/shared/gguf-models'
import { fromRecordedMeta, writeGgufFile, type RecordedHeader } from '../fixtures/local-enhancer/gguf-writer'

/**
 * what a GGUF file is, which projector is whose, split sets and an own file's launch facts — the rules
 * measured (the measurements, § Projector pairing, § Context, § Thinking,
 * § Decisions), against the measured recorded headers written back into a temp folder and against headers built in memory.
 */

const RECORDED = JSON.parse(
  readFileSync(join(__dirname, '../fixtures/local-enhancer/gguf-headers.json'), 'utf8')
) as { files: RecordedHeader[] }

/** A header built in memory: integers as u32, fractions as f32, strings, booleans, number arrays. */
function headerOf(meta: Record<string, string | number | boolean | number[]>, tensorCount = 10): GgufHeader {
  const metadata = new Map<string, GgufValue>()
  for (const [key, raw] of Object.entries(meta)) {
    if (typeof raw === 'string') metadata.set(key, { kind: 'string', value: raw, byteLength: Buffer.byteLength(raw) })
    else if (typeof raw === 'boolean') metadata.set(key, { kind: 'bool', value: raw })
    else if (Array.isArray(raw)) metadata.set(key, { kind: 'array', elementType: 'i32', count: raw.length, values: raw })
    else metadata.set(key, { kind: 'number', type: Number.isInteger(raw) ? 'u32' : 'f32', value: raw })
  }
  return { version: 3, tensorCount, metadata, metadataEnd: 1000, fileSize: 2000 }
}

const THINKING_TEMPLATE = "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}"
const PLAIN_TEMPLATE = '{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}'

function model(arch: string, width: number, extra: Record<string, string | number | boolean> = {}): GgufHeader {
  return headerOf({
    'general.architecture': arch,
    'general.type': 'model',
    [`${arch}.context_length`]: 131072,
    [`${arch}.embedding_length`]: width,
    'tokenizer.chat_template': PLAIN_TEMPLATE,
    'general.file_type': 15,
    ...extra
  })
}

function projector(type: string, visionDim: number | null, extra: Record<string, string | number | boolean> = {}): GgufHeader {
  return headerOf({
    'general.architecture': 'clip',
    'general.type': 'mmproj',
    'clip.projector_type': type,
    'clip.has_vision_encoder': visionDim !== null,
    ...(visionDim === null ? {} : { 'clip.vision.projection_dim': visionDim }),
    'general.file_type': 1,
    ...extra
  })
}

const file = (fileName: string, header: GgufHeader): GgufFolderFile => ({ fileName, facts: classifyGguf(header) })

let scratch = ''
const recordedFacts = new Map<string, GgufFileFacts>()

beforeAll(async () => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-gguf-models-'))
  for (const entry of RECORDED.files) {
    const name = entry.file.split(/[\\/]/).pop()!
    const path = join(scratch, name)
    await writeGgufFile(path, { version: entry.version, tensorCount: entry.tensorCount, metadata: fromRecordedMeta(entry.meta) })
    const result = await readGgufHeader(path)
    if (!result.ok) throw new Error(`${name}: ${result.refusal}`)
    recordedFacts.set(name, classifyGguf(result.header))
  }
}, 120_000)

afterAll(() => {
  rmSync(scratch, { recursive: true, force: true })
})

describe('classifyGguf — recorded headers', () => {
  it('reads each recorded file as it was measured', () => {
    expect(recordedFacts.get('Qwen3.5-4B.Q4_K_M.gguf')).toMatchObject({
      kind: 'model',
      architecture: 'qwen35',
      contextLength: 262144,
      embeddingLength: 2560,
      fileType: 15,
      quantisation: 'Q4_K_M',
      split: null,
      chatTemplate: { byteLength: 7816 }
    })
    expect(recordedFacts.get('gemma-4-E2B_q4_0-it.gguf')).toMatchObject({
      kind: 'model',
      architecture: 'gemma4',
      contextLength: 131072,
      embeddingLength: 1536,
      quantisation: 'Q4_0',
      chatTemplate: { byteLength: 18569 }
    })
    expect(recordedFacts.get('Qwen3.5-4B.BF16-mmproj.gguf')).toMatchObject({
      kind: 'projector',
      quantisation: 'BF16',
      projector: { projectorType: 'qwen3vl_merger', hasVision: true, hasAudio: false, visionDim: 2560, audioDim: null }
    })
    // An older projector: no general.type, no general.file_type. `clip` alone decides.
    expect(recordedFacts.get('mmproj-mlabonne_gemma-3-27b-it-abliterated-f32.gguf')).toMatchObject({
      kind: 'projector',
      fileType: null,
      projector: { projectorType: 'gemma3', visionDim: 5376 }
    })
    expect(recordedFacts.get('mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf')).toMatchObject({
      kind: 'projector',
      quantisation: 'F16',
      projector: { projectorType: 'gemma4v', hasVision: true, hasAudio: true, visionDim: 2560, audioDim: 2560 }
    })
    expect(recordedFacts.get('embeddinggemma-300m-qat-Q4_0.gguf')).toMatchObject({ kind: 'embedding', name: 'EmbeddingGemma 300m' })
    expect(recordedFacts.get('Qwen3.5-4B.Q4_K_M-00001-of-00003.gguf')).toMatchObject({
      kind: 'model',
      split: { index: 0, count: 3 }
    })
    expect(recordedFacts.get('Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf')).toMatchObject({
      kind: 'splitPart',
      architecture: null,
      split: { index: 1, count: 3 }
    })
  })

  it('offers only the language models among them', () => {
    const offered = [...recordedFacts].filter(([, facts]) => ggufOwnFileLaunch(facts) !== null).map(([name]) => name)
    expect(offered.sort()).toEqual(['Qwen3.5-4B.Q4_K_M-00001-of-00003.gguf', 'Qwen3.5-4B.Q4_K_M.gguf', 'gemma-4-E2B_q4_0-it.gguf'])
  })
})

describe('classifyGguf — the rule', () => {
  it('a projector by general.type mmproj alone, an embedding model by its pooling type', () => {
    expect(classifyGguf(headerOf({ 'general.architecture': 'foo', 'general.type': 'mmproj' })).kind).toBe('projector')
    expect(classifyGguf(model('gemma-embedding', 768, { 'gemma-embedding.pooling_type': 1 })).kind).toBe('embedding')
  })

  it('a file with no tensors is vocabulary-only, even with a template', () => {
    const header = { ...model('llama', 4096), tensorCount: 0 }
    expect(classifyGguf(header).kind).toBe('vocabulary')
  })

  it('a first split part with no tensors (llama-gguf-split --no-tensor-first-split) is a model, not vocabulary', () => {
    const header = { ...model('qwen35', 2560, { 'split.no': 0, 'split.count': 2, 'split.tensors.count': 426 }), tensorCount: 0 }
    expect(classifyGguf(header)).toMatchObject({ kind: 'model', split: { index: 0, count: 2 } })
  })

  it('a model without a chat template, a context length or a width is not offered, with the reason', () => {
    const without = (key: string): GgufHeader => {
      const header = model('llama', 4096)
      const metadata = new Map(header.metadata)
      metadata.delete(key)
      return { ...header, metadata }
    }
    expect(classifyGguf(without('tokenizer.chat_template'))).toMatchObject({ kind: 'other', reason: 'noChatTemplate' })
    expect(classifyGguf(without('llama.context_length'))).toMatchObject({ kind: 'other', reason: 'noContextLength' })
    expect(classifyGguf(without('llama.embedding_length'))).toMatchObject({ kind: 'other', reason: 'noEmbeddingLength' })
    expect(classifyGguf(without('general.architecture'))).toMatchObject({ kind: 'other', reason: 'noArchitecture' })
    expect(classifyGguf(model('llama', 4096, { 'llama.context_length': 0 }))).toMatchObject({ reason: 'noContextLength' })
  })

  it('a context length written as a fraction is not a context length', () => {
    expect(classifyGguf(model('llama', 4096, { 'llama.context_length': 4096.5 }))).toMatchObject({ reason: 'noContextLength' })
  })

  it('names an unlisted file type by number only', () => {
    expect(classifyGguf(model('llama', 4096, { 'general.file_type': 99 }))).toMatchObject({ fileType: 99, quantisation: null })
  })

  it("keeps general.name as plain text, its control characters gone, its length bounded", () => {
    const name = ` My${String.fromCharCode(0)} Model
${String.fromCharCode(0x2028)}x `
    expect(classifyGguf(model('llama', 4096, { 'general.name': name })).name).toBe('My Model x')
    expect(classifyGguf(model('llama', 4096, { 'general.name': '\u0007  ' })).name).toBeNull()
    expect(ggufPlainText('a'.repeat(500))).toHaveLength(200)
    // a direction override or a hidden mark would turn round the app's own words after the name, in a label
    // or a message that cannot isolate it. What joins letters (Persian's ZWNJ, an emoji's ZWJ) stays.
    expect(ggufPlainText('Lantern\u202e.fugg\u202c \u20664B\u2069\u200e\u200f\u200b\ufeff')).toBe('Lantern.fugg 4B')
    // The Arabic letter mark is one too ( audit).
    expect(ggufPlainText('Lantern\u061c 4B')).toBe('Lantern 4B')
    expect(ggufPlainText('\u0645\u06cc\u200c\u0631\u0648\u062f')).toBe('\u0645\u06cc\u200c\u0631\u0648\u062f')
  })
})

describe('ggufOwnFileLaunch — context and thinking', () => {
  it('starts an own file at the smaller of its trained context and 32,768', () => {
    expect(GGUF_OWN_FILE_CONTEXT_CAP).toBe(32768)
    expect(ggufOwnFileLaunch(recordedFacts.get('Qwen3.5-4B.Q4_K_M.gguf')!)?.contextLength).toBe(32768)
    expect(ggufOwnFileLaunch(classifyGguf(model('llama', 4096, { 'llama.context_length': 8192 })))?.contextLength).toBe(8192)
  })

  it('gives a thinking switch only when the template names enable_thinking', () => {
    expect(ggufOwnFileLaunch(classifyGguf(model('qwen35', 2560, { 'tokenizer.chat_template': THINKING_TEMPLATE }))))
      .toEqual({ contextLength: 32768, thinkingSwitch: true })
    expect(ggufOwnFileLaunch(classifyGguf(model('gemma3', 5376)))).toEqual({ contextLength: 32768, thinkingSwitch: false })
    // "/think" tags or reasoning_effort alone were not measured as a switch.
    expect(
      ggufOwnFileLaunch(classifyGguf(model('x', 1, { 'tokenizer.chat_template': '{% if reasoning_effort %}/think{% endif %}' })))
        ?.thinkingSwitch
    ).toBe(false)
  })

  it('gives no switch when the template was too long to read', async () => {
    const path = join(scratch, 'long-template.gguf')
    await writeGgufFile(path, {
      metadata: [
        ['general.architecture', { type: 'string', value: 'qwen35' }],
        ['qwen35.context_length', { type: 'u32', value: 4096 }],
        ['qwen35.embedding_length', { type: 'u32', value: 2560 }],
        ['tokenizer.chat_template', { type: 'string', value: `${'x'.repeat(5000)} enable_thinking` }]
      ]
    })
    const read = await readGgufHeader(path, { ...GGUF_READ_LIMITS, maxStringBytes: 4096 })
    if (!read.ok) throw new Error(read.refusal)
    const facts = classifyGguf(read.header)
    expect(facts.chatTemplate).toEqual({ byteLength: 5016, namesEnableThinking: false })
    expect(ggufOwnFileLaunch(facts)?.thinkingSwitch).toBe(false)
  })

  it('has no launch facts for any other kind', () => {
    for (const name of ['Qwen3.5-4B.BF16-mmproj.gguf', 'embeddinggemma-300m-qat-Q4_0.gguf', 'Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf']) {
      expect(ggufOwnFileLaunch(recordedFacts.get(name)!)).toBeNull()
    }
  })
})

describe('pairGgufProjectors', () => {
  const recordedFile = (name: string): GgufFolderFile => ({ fileName: name, facts: recordedFacts.get(name)! })

  it("pairs a model with its own projector (Qwen3.5-4B's folder)", () => {
    const pairs = pairGgufProjectors([recordedFile('Qwen3.5-4B.Q4_K_M.gguf'), recordedFile('Qwen3.5-4B.BF16-mmproj.gguf')])
    expect(pairs.get('Qwen3.5-4B.Q4_K_M.gguf')).toEqual({ projector: 'Qwen3.5-4B.BF16-mmproj.gguf', reason: 'paired' })
  })

  it('never gives a width that differs (Gemma 4 E4B, 2,560, beside Gemma 3 27B’s 5,376 projector)', () => {
    const pairs = pairGgufProjectors([
      file('gemma-4-e4b.gguf', model('gemma4', 2560)),
      recordedFile('mmproj-mlabonne_gemma-3-27b-it-abliterated-f32.gguf')
    ])
    expect(pairs.get('gemma-4-e4b.gguf')).toEqual({ projector: null, reason: 'none' })
  })

  it("never gives Qwen3.5-4B's projector to Gemma 4 E4B of the same width (measured: wrong answers, no warning)", () => {
    const alone = pairGgufProjectors([file('gemma-4-e4b.gguf', model('gemma4', 2560)), recordedFile('Qwen3.5-4B.BF16-mmproj.gguf')])
    expect(alone.get('gemma-4-e4b.gguf')).toEqual({ projector: null, reason: 'none' })
    const mixed = pairGgufProjectors([
      file('gemma-4-e4b.gguf', model('gemma4', 2560)),
      recordedFile('Qwen3.5-4B.Q4_K_M.gguf'),
      recordedFile('Qwen3.5-4B.BF16-mmproj.gguf')
    ])
    expect(mixed.get('gemma-4-e4b.gguf')).toEqual({ projector: null, reason: 'none' })
    expect(mixed.get('Qwen3.5-4B.Q4_K_M.gguf')).toEqual({ projector: 'Qwen3.5-4B.BF16-mmproj.gguf', reason: 'paired' })
  })

  it('pairs Gemma 4 E4B with its own vision-and-audio projector', () => {
    const pairs = pairGgufProjectors([
      file('Gemma-4-E4B-Q8_0.gguf', model('gemma4', 2560)),
      recordedFile('mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf')
    ])
    expect(pairs.get('Gemma-4-E4B-Q8_0.gguf')?.reason).toBe('paired')
  })

  it('a projector of an unmeasured family that fits models of two architectures belongs to neither', () => {
    const pairs = pairGgufProjectors([
      file('a.gguf', model('alpha', 4096)),
      file('b.gguf', model('beta', 4096)),
      file('mmproj.gguf', projector('somevision', 4096))
    ])
    expect(pairs.get('a.gguf')).toEqual({ projector: null, reason: 'ambiguous' })
    expect(pairs.get('b.gguf')).toEqual({ projector: null, reason: 'ambiguous' })
  })

  it('an unmeasured family that fits one architecture is paired by its width', () => {
    const pairs = pairGgufProjectors([
      file('a-q4.gguf', model('alpha', 4096)),
      file('a-q8.gguf', model('alpha', 4096, { 'general.file_type': 7 })),
      file('mmproj.gguf', projector('somevision', 4096))
    ])
    expect(pairs.get('a-q4.gguf')).toEqual({ projector: 'mmproj.gguf', reason: 'paired' })
    expect(pairs.get('a-q8.gguf')).toEqual({ projector: 'mmproj.gguf', reason: 'paired' })
  })

  it('several precisions of one projector: F16 / BF16, then F32, then unwritten, then quantised; ties by name', () => {
    const base = (fileType: number | null): GgufHeader => {
      const header = projector('gemma4v', 2560)
      const metadata = new Map(header.metadata)
      if (fileType === null) metadata.delete('general.file_type')
      else metadata.set('general.file_type', { kind: 'number', type: 'u32', value: fileType })
      return { ...header, metadata }
    }
    const m = file('model.gguf', model('gemma4', 2560))
    const pick = (...projectors: GgufFolderFile[]): string | null => pairGgufProjectors([m, ...projectors]).get('model.gguf')!.projector
    expect(pick(file('p-q8.gguf', base(7)), file('p-f32.gguf', base(0)), file('p-bf16.gguf', base(32)))).toBe('p-bf16.gguf')
    expect(pick(file('p-q8.gguf', base(7)), file('p-f32.gguf', base(0)))).toBe('p-f32.gguf')
    expect(pick(file('p-q8.gguf', base(7)), file('p-old.gguf', base(null)))).toBe('p-old.gguf')
    expect(pick(file('z-f16.gguf', base(1)), file('a-bf16.gguf', base(32)))).toBe('a-bf16.gguf')
  })

  it('candidates that are different projectors: none, never a guess', () => {
    const pairs = pairGgufProjectors([
      file('model.gguf', model('alpha', 4096)),
      file('one.gguf', projector('somevision', 4096)),
      file('two.gguf', projector('othervision', 4096))
    ])
    expect(pairs.get('model.gguf')).toEqual({ projector: null, reason: 'ambiguous' })
  })

  it('a projector that only hears is matched by its audio width', () => {
    const hears = headerOf({
      'general.architecture': 'clip',
      'clip.has_audio_encoder': true,
      'clip.audio.projection_dim': 2048,
      'clip.audio.projector_type': 'someaudio'
    })
    const pairs = pairGgufProjectors([file('model.gguf', model('alpha', 2048)), file('ears.gguf', hears)])
    expect(pairs.get('model.gguf')).toEqual({ projector: 'ears.gguf', reason: 'paired' })
  })

  it('a model alone is text-only', () => {
    expect(pairGgufProjectors([file('model.gguf', model('alpha', 2048))]).get('model.gguf')).toEqual({ projector: null, reason: 'none' })
  })
})

describe('split files', () => {
  const firstName = 'Qwen3.5-4B.Q4_K_M-00001-of-00003.gguf'
  const first = (): GgufFolderFile => ({ fileName: firstName, facts: recordedFacts.get(firstName)! })
  const part = (index: number, count = 3): GgufFileFacts =>
    classifyGguf(headerOf({ 'split.no': index, 'split.count': count, 'split.tensors.count': 426 }, 100))

  it('names parts as llama.cpp does', () => {
    expect(ggufSplitPartName('Qwen3.5-4B.Q4_K_M', 2, 3)).toBe('Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf')
  })

  it('offers the first part when every part is beside it, under its name and of this set', () => {
    const folder = [
      { fileName: firstName, facts: first().facts },
      { fileName: 'Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf', facts: recordedFacts.get('Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf')! },
      { fileName: 'qwen3.5-4b.Q4_K_M-00003-OF-00003.GGUF', facts: part(2) }
    ]
    expect(ggufSplitSet(first(), folder)).toEqual({
      ok: true,
      parts: [firstName, 'Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf', 'qwen3.5-4b.Q4_K_M-00003-OF-00003.GGUF']
    })
  })

  it('refuses a set with a part missing, a part of another set, an unreadable part, or a renamed first part', () => {
    const second = { fileName: 'Qwen3.5-4B.Q4_K_M-00002-of-00003.gguf', facts: part(1) }
    expect(ggufSplitSet(first(), [second])).toEqual({ ok: false, problem: 'partMissing' })
    expect(
      ggufSplitSet(first(), [second, { fileName: 'Qwen3.5-4B.Q4_K_M-00003-of-00003.gguf', facts: part(2, 4) }])
    ).toEqual({ ok: false, problem: 'partMismatch' })
    expect(
      ggufSplitSet(first(), [second, { fileName: 'Qwen3.5-4B.Q4_K_M-00003-of-00003.gguf', facts: part(1) }])
    ).toEqual({ ok: false, problem: 'partMismatch' })
    expect(ggufSplitSet(first(), [second, { fileName: 'Qwen3.5-4B.Q4_K_M-00003-of-00003.gguf', facts: null }])).toEqual({
      ok: false,
      problem: 'partMismatch'
    })
    expect(ggufSplitSet({ fileName: 'qwen-part-one.gguf', facts: first().facts }, [second])).toEqual({ ok: false, problem: 'badName' })
    expect(ggufSplitSet({ fileName: 'Qwen3.5-4B.Q4_K_M-00001-of-00004.gguf', facts: first().facts }, [second])).toEqual({
      ok: false,
      problem: 'badName'
    })
  })
})
