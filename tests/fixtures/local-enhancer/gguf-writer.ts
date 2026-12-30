import { open, truncate } from 'node:fs/promises'
import { GGUF_VALUE_TYPES, type GgufValueType } from '../../../src/shared/gguf-models'

/**
 * Writes small synthetic GGUF files for the tests: a header (magic, version, counts, metadata) and,
 * optionally, padding standing for tensor data. No tensor infos are written: the reader stops at the metadata's end.
 * `fromRecordedMeta` turns one of the measured recorded headers (`gguf-headers.json`, measured, never edited) back into
 * metadata of the same keys, types and counts — the recording keeps an array as `string[248320]` and a long string as
 * its length, so the strings written are stand-ins of the recorded sizes, never the files' own text.
 */

type FixedType = Exclude<GgufValueType, 'string' | 'array'>

export type GgufWriteValue =
  | { readonly type: FixedType; readonly value: number | boolean }
  | { readonly type: 'string'; readonly value: string }
  | { readonly type: 'array'; readonly elementType: FixedType; readonly values: readonly (number | boolean)[] }
  | { readonly type: 'array'; readonly elementType: 'string'; readonly values: readonly string[] }
  /** A string array of `count` elements, `make(i)` each, written in chunks. */
  | { readonly type: 'array'; readonly elementType: 'string'; readonly count: number; readonly make: (index: number) => string }
  /** A fixed array of `count` zeros, written in chunks. */
  | { readonly type: 'array'; readonly elementType: FixedType; readonly count: number }
  /** Raw: a type id and the bytes after it (for malformed files). */
  | { readonly type: 'raw'; readonly typeId: number; readonly bytes: Buffer }

export interface GgufWriteSpec {
  readonly magic?: string
  readonly version?: number
  readonly tensorCount?: number
  /** Overrides the key count written (for a header that lies about it). */
  readonly keyCount?: number | bigint
  readonly metadata: readonly (readonly [string, GgufWriteValue])[]
  /** Bytes after the metadata, as zeros (standing for tensor data). */
  readonly padBytes?: number
}

const BYTES: Readonly<Record<FixedType, number>> = {
  u8: 1,
  i8: 1,
  u16: 2,
  i16: 2,
  u32: 4,
  i32: 4,
  f32: 4,
  bool: 1,
  u64: 8,
  i64: 8,
  f64: 8
}

const typeId = (type: GgufValueType): number => GGUF_VALUE_TYPES.indexOf(type)

function u32(value: number): Buffer {
  const buffer = Buffer.alloc(4)
  buffer.writeUInt32LE(value, 0)
  return buffer
}

function u64(value: number | bigint): Buffer {
  const buffer = Buffer.alloc(8)
  buffer.writeBigUInt64LE(BigInt(value), 0)
  return buffer
}

function str(text: string): Buffer {
  const bytes = Buffer.from(text, 'utf8')
  return Buffer.concat([u64(bytes.length), bytes])
}

function fixed(type: FixedType, value: number | boolean): Buffer {
  const buffer = Buffer.alloc(BYTES[type])
  const n = typeof value === 'boolean' ? Number(value) : value
  switch (type) {
    case 'u8':
    case 'bool':
      buffer.writeUInt8(n, 0)
      break
    case 'i8':
      buffer.writeInt8(n, 0)
      break
    case 'u16':
      buffer.writeUInt16LE(n, 0)
      break
    case 'i16':
      buffer.writeInt16LE(n, 0)
      break
    case 'u32':
      buffer.writeUInt32LE(n, 0)
      break
    case 'i32':
      buffer.writeInt32LE(n, 0)
      break
    case 'f32':
      buffer.writeFloatLE(n, 0)
      break
    case 'u64':
      buffer.writeBigUInt64LE(BigInt(n), 0)
      break
    case 'i64':
      buffer.writeBigInt64LE(BigInt(n), 0)
      break
    case 'f64':
      buffer.writeDoubleLE(n, 0)
      break
  }
  return buffer
}

function* valueChunks(value: GgufWriteValue): Generator<Buffer> {
  if (value.type === 'raw') {
    yield u32(value.typeId)
    yield value.bytes
    return
  }
  if (value.type === 'string') {
    yield u32(typeId('string'))
    yield str(value.value)
    return
  }
  if (value.type !== 'array') {
    yield u32(typeId(value.type))
    yield fixed(value.type, value.value)
    return
  }
  yield u32(typeId('array'))
  yield u32(typeId(value.elementType))
  if ('values' in value) {
    yield u64(value.values.length)
    for (const element of value.values) {
      yield typeof element === 'string' ? str(element) : fixed(value.elementType as FixedType, element)
    }
    return
  }
  yield u64(value.count)
  if ('make' in value) {
    let batch: Buffer[] = []
    for (let index = 0; index < value.count; index += 1) {
      batch.push(str(value.make(index)))
      if (batch.length === 8192) {
        yield Buffer.concat(batch)
        batch = []
      }
    }
    if (batch.length > 0) yield Buffer.concat(batch)
    return
  }
  let left = value.count * BYTES[value.elementType as FixedType]
  while (left > 0) {
    const n = Math.min(left, 1 << 20)
    yield Buffer.alloc(n)
    left -= n
  }
}

/** Writes the file; answers where its metadata ends and its size. */
export async function writeGgufFile(path: string, spec: GgufWriteSpec): Promise<{ metadataEnd: number; size: number }> {
  const handle = await open(path, 'w')
  let position = 0
  const write = async (buffer: Buffer): Promise<void> => {
    await handle.write(buffer, 0, buffer.length, position)
    position += buffer.length
  }
  try {
    await write(Buffer.from(spec.magic ?? 'GGUF', 'latin1'))
    await write(u32(spec.version ?? 3))
    await write(u64(spec.tensorCount ?? 1))
    await write(u64(spec.keyCount ?? spec.metadata.length))
    for (const [key, value] of spec.metadata) {
      await write(str(key))
      for (const chunk of valueChunks(value)) await write(chunk)
    }
  } finally {
    await handle.close()
  }
  const metadataEnd = position
  const size = metadataEnd + (spec.padBytes ?? 0)
  if (size > metadataEnd) await truncate(path, size)
  return { metadataEnd, size }
}

/** A file cut to its first `bytes` bytes. */
export async function cutFile(path: string, bytes: number): Promise<void> {
  await truncate(path, bytes)
}

const RECORDED_ARRAY = /^(u8|i8|u16|i16|u32|i32|f32|bool|string|u64|i64|f64)\[(\d+)\]$/
const RECORDED_LONG_STRING = /^<string (\d+) chars sha256:[0-9a-f]+>$/

export interface RecordedHeader {
  readonly file: string
  readonly version: number
  readonly tensorCount: number
  readonly kvCount: number
  readonly meta: Readonly<Record<string, unknown>>
}

/**
 * One recorded header's metadata as values to write: an integer as u32 (u64 past 2^32, i32 below 0), a fraction as
 * f32, a boolean as bool, `type[N]` as an array of N stand-ins, a long string as `template(length)` of that length,
 * a short array as its values.
 */
export function fromRecordedMeta(
  meta: Readonly<Record<string, unknown>>,
  template: (length: number) => string = (length) => 'x'.repeat(length)
): (readonly [string, GgufWriteValue])[] {
  return Object.entries(meta).map(([key, raw]): readonly [string, GgufWriteValue] => {
    if (typeof raw === 'boolean') return [key, { type: 'bool', value: raw }]
    if (typeof raw === 'number') {
      if (!Number.isInteger(raw)) return [key, { type: 'f32', value: raw }]
      if (raw < 0) return [key, { type: 'i32', value: raw }]
      return [key, { type: raw > 0xffffffff ? 'u64' : 'u32', value: raw }]
    }
    if (Array.isArray(raw)) {
      const numbers = raw as number[]
      return [key, { type: 'array', elementType: numbers.every(Number.isInteger) ? 'i32' : 'f32', values: numbers }]
    }
    const text = String(raw)
    const array = RECORDED_ARRAY.exec(text)
    if (array !== null) {
      const elementType = array[1] as FixedType | 'string'
      const count = Number(array[2])
      if (elementType === 'string') return [key, { type: 'array', elementType, count, make: (i) => `t${i}` }]
      return [key, { type: 'array', elementType, count }]
    }
    const long = RECORDED_LONG_STRING.exec(text)
    if (long !== null) return [key, { type: 'string', value: template(Number(long[1])) }]
    return [key, { type: 'string', value: text }]
  })
}
