import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { GGUF_READ_LIMITS, readGgufHeader } from '../../src/main/gguf-header'
import type { GgufHeaderResult, GgufValue } from '../../src/shared/gguf-models'
import {
  cutFile,
  fromRecordedMeta,
  writeGgufFile,
  type GgufWriteValue,
  type RecordedHeader
} from '../fixtures/local-enhancer/gguf-writer'

/**
 * the GGUF header reader. Every file it reads is written by the test into its own temp folder; the
 * recorded headers (`tests/fixtures/local-enhancer/gguf-headers.json`, the measured, measured) are only read as JSON and
 * written back as synthetic files of the same keys, types and counts. No test opens a path the recording names.
 */

const RECORDED = JSON.parse(
  readFileSync(join(__dirname, '../fixtures/local-enhancer/gguf-headers.json'), 'utf8')
) as { files: RecordedHeader[] }

let scratch = ''
beforeAll(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-gguf-header-'))
})
afterAll(() => {
  rmSync(scratch, { recursive: true, force: true })
})

let counter = 0
const fresh = (name = 'file.gguf'): string => {
  counter += 1
  const folder = join(scratch, `case-${counter}`)
  mkdirSync(folder)
  return join(folder, name)
}

const small: (readonly [string, GgufWriteValue])[] = [
  ['general.architecture', { type: 'string', value: 'qwen35' }],
  ['general.name', { type: 'string', value: 'Small' }],
  ['qwen35.context_length', { type: 'u32', value: 262144 }],
  ['qwen35.rope.freq_base', { type: 'f32', value: 10000000 }],
  ['qwen35.big', { type: 'u64', value: 2 ** 40 }],
  ['qwen35.negative', { type: 'i32', value: -7 }],
  ['clip.has_vision_encoder', { type: 'bool', value: true }],
  ['general.tags', { type: 'array', elementType: 'string', values: ['a', 'b'] }],
  ['qwen35.rope.dimension_sections', { type: 'array', elementType: 'i32', values: [11, 11, 10, 0] }],
  ['tokenizer.ggml.tokens', { type: 'array', elementType: 'string', count: 40, make: (i) => `tok${i}` }],
  ['tokenizer.chat_template', { type: 'string', value: '{% if enable_thinking %}think{% endif %}' }]
]

function header(result: GgufHeaderResult) {
  if (!result.ok) throw new Error(`refused: ${result.refusal}`)
  return result.header
}

describe('readGgufHeader — what it reads', () => {
  it('reads the counts and every value type, keeping small arrays and skipping large ones', async () => {
    const path = fresh()
    const written = await writeGgufFile(path, { tensorCount: 426, metadata: small, padBytes: 4096 })
    const read = header(await readGgufHeader(path))
    expect(read.version).toBe(3)
    expect(read.tensorCount).toBe(426)
    expect(read.metadataEnd).toBe(written.metadataEnd)
    expect(read.fileSize).toBe(written.size)
    expect(read.metadata.size).toBe(small.length)
    expect(read.metadata.get('general.architecture')).toEqual({ kind: 'string', value: 'qwen35', byteLength: 6 })
    expect(read.metadata.get('qwen35.context_length')).toEqual({ kind: 'number', type: 'u32', value: 262144 })
    expect(read.metadata.get('qwen35.rope.freq_base')).toEqual({ kind: 'number', type: 'f32', value: 10000000 })
    expect(read.metadata.get('qwen35.big')).toEqual({ kind: 'number', type: 'u64', value: 2 ** 40 })
    expect(read.metadata.get('qwen35.negative')).toEqual({ kind: 'number', type: 'i32', value: -7 })
    expect(read.metadata.get('clip.has_vision_encoder')).toEqual({ kind: 'bool', value: true })
    expect(read.metadata.get('general.tags')).toEqual({ kind: 'array', elementType: 'string', count: 2, values: ['a', 'b'] })
    expect(read.metadata.get('qwen35.rope.dimension_sections')).toEqual({
      kind: 'array',
      elementType: 'i32',
      count: 4,
      values: [11, 11, 10, 0]
    })
    expect(read.metadata.get('tokenizer.ggml.tokens')).toEqual({ kind: 'array', elementType: 'string', count: 40, values: null })
  })

  it('reads version 2 too', async () => {
    const path = fresh()
    await writeGgufFile(path, { version: 2, metadata: small })
    expect(header(await readGgufHeader(path)).version).toBe(2)
  })

  it('opens the file read only: its bytes and its time are unchanged', async () => {
    const path = fresh()
    await writeGgufFile(path, { metadata: small, padBytes: 1000 })
    const before = { hash: createHash('sha256').update(readFileSync(path)).digest('hex'), mtime: statSync(path).mtimeMs }
    await readGgufHeader(path)
    expect(createHash('sha256').update(readFileSync(path)).digest('hex')).toBe(before.hash)
    expect(statSync(path).mtimeMs).toBe(before.mtime)
  })

  it("keeps a long string's length and skips its text past maxStringBytes, without refusing the file", async () => {
    const path = fresh()
    await writeGgufFile(path, { metadata: [['tokenizer.chat_template', { type: 'string', value: 'y'.repeat(5000) }]] })
    const read = header(await readGgufHeader(path, { ...GGUF_READ_LIMITS, maxStringBytes: 4096 }))
    expect(read.metadata.get('tokenizer.chat_template')).toEqual({ kind: 'string', value: null, byteLength: 5000 })
  })
})

describe('readGgufHeader — recorded headers, written back', () => {
  it.each(RECORDED.files.map((file) => [file.file.split(/[\\/]/).pop()!, file] as const))(
    '%s reads with the recorded version, counts, keys and values',
    async (_name, recorded) => {
      const path = fresh()
      await writeGgufFile(path, {
        version: recorded.version,
        tensorCount: recorded.tensorCount,
        metadata: fromRecordedMeta(recorded.meta)
      })
      const read = header(await readGgufHeader(path))
      expect(read.version).toBe(recorded.version)
      expect(read.tensorCount).toBe(recorded.tensorCount)
      expect(read.metadata.size).toBe(recorded.kvCount)
      for (const [key, raw] of Object.entries(recorded.meta)) {
        const value = read.metadata.get(key) as GgufValue
        if (typeof raw === 'number') {
          expect(value.kind).toBe('number')
          if (value.kind === 'number') expect(value.value).toBeCloseTo(raw, Number.isInteger(raw) ? 0 : 5)
        } else if (typeof raw === 'boolean') expect(value).toEqual({ kind: 'bool', value: raw })
        else if (Array.isArray(raw)) expect(value.kind === 'array' && value.values?.length).toBe(raw.length)
        else {
          const array = /^(\w+)\[(\d+)\]$/.exec(String(raw))
          const long = /^<string (\d+) chars/.exec(String(raw))
          if (array !== null) expect(value.kind === 'array' && value.count).toBe(Number(array[2]))
          else if (long !== null) expect(value.kind === 'string' && value.byteLength).toBe(Number(long[1]))
          else expect(value).toEqual({ kind: 'string', value: raw, byteLength: Buffer.byteLength(String(raw)) })
        }
      }
    },
    60_000
  )
})

describe('readGgufHeader — bounded', () => {
  it('reads far less than the file: a large tokenizer is walked, fixed arrays skipped unread, tensors never read', async () => {
    const path = fresh()
    const count = 300_000
    const written = await writeGgufFile(path, {
      metadata: [
        ['general.architecture', { type: 'string', value: 'gemma4' }],
        ['tokenizer.ggml.tokens', { type: 'array', elementType: 'string', count, make: (i) => `token-${i}` }],
        // 32 MiB of floats: skipped by its size, never read.
        ['tokenizer.ggml.scores', { type: 'array', elementType: 'f32', count: 8 * 1024 * 1024 }],
        ['tokenizer.ggml.token_type', { type: 'array', elementType: 'i32', count }],
        ['tokenizer.chat_template', { type: 'string', value: 'template' }]
      ],
      // 96 MiB standing for tensor data.
      padBytes: 96 * 1024 * 1024
    })
    const started = Date.now()
    const result = await readGgufHeader(path)
    const elapsed = Date.now() - started
    const read = header(result)
    expect(read.metadataEnd).toBe(written.metadataEnd)
    expect(read.metadata.get('tokenizer.ggml.tokens')).toMatchObject({ count, values: null })
    expect(read.metadata.get('tokenizer.ggml.scores')).toMatchObject({ count: 8 * 1024 * 1024, values: null })
    expect(read.metadata.get('tokenizer.chat_template')).toMatchObject({ value: 'template' })
    // The strings (a few MB) and a chunk or two: never the 32 MiB array, never the tensor data.
    const stringBytes = written.metadataEnd - 8 * 1024 * 1024 * 4 - count * 4
    expect(result.bytesRead).toBeLessThan(stringBytes + 4 * GGUF_READ_LIMITS.chunkBytes)
    expect(result.bytesRead).toBeLessThan(written.size / 10)
    // Generous: kept loose for a loaded machine.
    expect(elapsed).toBeLessThan(20_000)
  }, 120_000)

  it('refuses a header past maxHeaderBytes without reading past it', async () => {
    const path = fresh()
    await writeGgufFile(path, {
      metadata: [['tokenizer.ggml.tokens', { type: 'array', elementType: 'string', count: 20_000, make: (i) => `t${i}` }]],
      padBytes: 1 << 20
    })
    const limit = 64 * 1024
    const result = await readGgufHeader(path, { ...GGUF_READ_LIMITS, maxHeaderBytes: limit })
    expect(result).toMatchObject({ ok: false, refusal: 'pastLimit', limit: 'headerBytes' })
    expect(result.bytesRead).toBeLessThanOrEqual(limit)
  })

  it('refuses more keys than maxKeyCount before reading them', async () => {
    const path = fresh()
    await writeGgufFile(path, { metadata: small, keyCount: 5000 })
    expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'pastLimit', limit: 'keyCount' })
  })

  it('refuses a key longer than GGUF allows', async () => {
    const path = fresh()
    await writeGgufFile(path, { metadata: [['k'.repeat(70_000), { type: 'u32', value: 1 }]] })
    expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'malformed', limit: 'keyBytes' })
  })

  it('refuses an array whose count the bytes left cannot hold, before any loop', async () => {
    for (const [elementType, count] of [
      ['string', 2 ** 40],
      ['f32', 2 ** 40],
      ['u8', 2 ** 52]
    ] as const) {
      const path = fresh()
      const bytes = Buffer.alloc(12)
      bytes.writeUInt32LE(elementType === 'string' ? 8 : elementType === 'f32' ? 6 : 0, 0)
      bytes.writeBigUInt64LE(BigInt(count), 4)
      await writeGgufFile(path, { metadata: [['huge', { type: 'raw', typeId: 9, bytes }]] })
      const started = Date.now()
      expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'pastLimit' })
      expect(Date.now() - started).toBeLessThan(5000)
    }
  })

  it('refuses a length past 2^53', async () => {
    const path = fresh()
    const bytes = Buffer.alloc(8)
    bytes.writeBigUInt64LE(2n ** 60n, 0)
    await writeGgufFile(path, { metadata: [['s', { type: 'raw', typeId: 8, bytes }]] })
    expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'pastLimit' })
  })
})

describe('readGgufHeader — typed refusals, never a throw', () => {
  it('a wrong magic, an empty file and a short file are not GGUF', async () => {
    const wrong = fresh()
    await writeGgufFile(wrong, { magic: 'GGML', metadata: small })
    expect(await readGgufHeader(wrong)).toMatchObject({ ok: false, refusal: 'notGguf' })
    const empty = fresh()
    writeFileSync(empty, '')
    expect(await readGgufHeader(empty)).toMatchObject({ ok: false, refusal: 'notGguf' })
    const short = fresh()
    writeFileSync(short, 'GG')
    expect(await readGgufHeader(short)).toMatchObject({ ok: false, refusal: 'notGguf' })
    const text = fresh('notes.gguf')
    writeFileSync(text, 'just some text that is not a model at all')
    expect(await readGgufHeader(text)).toMatchObject({ ok: false, refusal: 'notGguf' })
  })

  it('refuses version 1, a future version and a big-endian file, naming the number read', async () => {
    for (const [version, read] of [
      [1, 1],
      [4, 4],
      [0x03000000, 0x03000000]
    ] as const) {
      const path = fresh()
      await writeGgufFile(path, { version, metadata: small })
      expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'unsupportedVersion', version: read })
    }
  })

  it('every cut inside the metadata is truncated, never a throw', async () => {
    const path = fresh()
    const { metadataEnd } = await writeGgufFile(path, { metadata: small })
    const whole = readFileSync(path)
    const cut = fresh()
    for (let bytes = 0; bytes <= metadataEnd; bytes += 1) {
      writeFileSync(cut, whole.subarray(0, bytes))
      const result = await readGgufHeader(cut)
      if (bytes < 4) expect(result).toMatchObject({ ok: false, refusal: 'notGguf' })
      else if (bytes < metadataEnd) expect(result).toMatchObject({ ok: false, refusal: 'truncated' })
      else expect(result.ok).toBe(true)
    }
  })

  it('a file cut inside its tokenizer array is truncated', async () => {
    const path = fresh()
    const { metadataEnd } = await writeGgufFile(path, {
      metadata: [['tokenizer.ggml.tokens', { type: 'array', elementType: 'string', count: 100_000, make: (i) => `t${i}` }]]
    })
    await cutFile(path, Math.floor(metadataEnd / 2))
    expect(await readGgufHeader(path)).toMatchObject({ ok: false, refusal: 'truncated' })
  })

  it('refuses a nested array, an unknown value type and a duplicate key as malformed', async () => {
    const nested = fresh()
    const nestedBytes = Buffer.alloc(12)
    nestedBytes.writeUInt32LE(9, 0)
    nestedBytes.writeBigUInt64LE(1n, 4)
    await writeGgufFile(nested, { metadata: [['n', { type: 'raw', typeId: 9, bytes: nestedBytes }]] })
    expect(await readGgufHeader(nested)).toMatchObject({ ok: false, refusal: 'malformed' })

    const unknown = fresh()
    await writeGgufFile(unknown, { metadata: [['u', { type: 'raw', typeId: 13, bytes: Buffer.alloc(8) }]] })
    expect(await readGgufHeader(unknown)).toMatchObject({ ok: false, refusal: 'malformed' })

    const unknownElement = fresh()
    const elementBytes = Buffer.alloc(12)
    elementBytes.writeUInt32LE(200, 0)
    await writeGgufFile(unknownElement, { metadata: [['e', { type: 'raw', typeId: 9, bytes: elementBytes }]] })
    expect(await readGgufHeader(unknownElement)).toMatchObject({ ok: false, refusal: 'malformed' })

    const duplicate = fresh()
    await writeGgufFile(duplicate, {
      metadata: [
        ['general.architecture', { type: 'string', value: 'a' }],
        ['general.architecture', { type: 'string', value: 'b' }]
      ]
    })
    expect(await readGgufHeader(duplicate)).toMatchObject({ ok: false, refusal: 'malformed' })
  })

  it('a missing file is unreadable, and a folder is not read as a file', async () => {
    expect(await readGgufHeader(join(scratch, 'missing.gguf'))).toMatchObject({ ok: false, refusal: 'unreadable' })
    const folder = join(scratch, 'a-folder.gguf')
    mkdirSync(folder)
    const result = await readGgufHeader(folder)
    expect(result.ok).toBe(false)
    if (!result.ok) expect(['unreadable', 'notAFile']).toContain(result.refusal)
  })
})
