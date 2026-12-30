import { open, type FileHandle } from 'node:fs/promises'
import {
  GGUF_VALUE_TYPES,
  type GgufHeaderRefusal,
  type GgufHeaderResult,
  type GgufNumberType,
  type GgufReadLimitName,
  type GgufScalar,
  type GgufValue,
  type GgufValueType
} from '@shared/gguf-models'

/**
 * The GGUF header reader: the magic, the version, the counts and the metadata of a `.gguf` file, read
 * in place, read only, and nothing past the metadata — no tensor info, no tensor data, nothing mapped or loaded, and
 * nothing run. The layout is ggml's GGUF (version 3: `GGUF`, a u32 version, a u64 tensor
 * count, a u64 key/value count, then the pairs).
 *
 * Bounded by `GgufReadLimits`: the metadata's size, the number of keys, a key's length, the strings it keeps and the
 * arrays it keeps. A fixed-size array (the tokenizer's scores and types) is skipped by arithmetic, without reading it;
 * a string array (the tokenizer's tokens and merges) is walked length by length, each string skipped, none kept.
 * Every count is checked against the bytes left before any loop. It never throws: a bad file is a typed refusal.
 */

export interface GgufReadLimits {
  /** The furthest byte the metadata may reach. */
  readonly maxHeaderBytes: number
  readonly maxKeyCount: number
  readonly maxKeyBytes: number
  /** A string value longer than this is skipped, unread (`value: null`), not refused. */
  readonly maxStringBytes: number
  /** An array of at most this many elements keeps its values. */
  readonly maxKeptArrayCount: number
  /** How much is read from the file at a time. */
  readonly chunkBytes: number
}

/**
 * The limits: the largest metadata seen was 15.8 MB (Gemma 4: 262,144 tokenizer strings, their
 * scores and types, and merges), so 64 MiB is four times it; the most keys seen were 49; templates reached 18.7 K
 * characters; GGUF's own rule caps a key at 65,535 bytes.
 */
export const GGUF_READ_LIMITS: GgufReadLimits = {
  maxHeaderBytes: 64 * 1024 * 1024,
  maxKeyCount: 4096,
  maxKeyBytes: 65_535,
  maxStringBytes: 1024 * 1024,
  maxKeptArrayCount: 16,
  chunkBytes: 1024 * 1024
}

/** The versions llama.cpp reads (it no longer reads 1). A big-endian file reads as another number and is refused. */
const SUPPORTED_VERSIONS = new Set([2, 3])

type GgufFixedType = Exclude<GgufValueType, 'string' | 'array'>

const SCALAR_BYTES: Readonly<Record<GgufFixedType, number>> = {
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

/** Ends a read with a typed refusal: caught inside `readGgufHeader`, never thrown out of it. */
class Stop extends Error {
  constructor(
    readonly refusal: GgufHeaderRefusal,
    readonly limit?: GgufReadLimitName,
    readonly version?: number
  ) {
    super(refusal)
  }
}

/**
 * Where a header is read from: an open file, or a file on Hugging Face read by ranges
 * (`src/main/hugging-face/hub.ts`). `read` fills `buffer` from `offset` with at most `length` bytes of the file at
 * `position` and says how many it got; 0 is the file's end.
 */
export interface GgufSource {
  readonly size: number
  read(buffer: Buffer, offset: number, length: number, position: number): Promise<{ readonly bytesRead: number }>
}

/** A positioned, buffered reader that may not pass `limit` or the end of the file. */
class Cursor {
  pos = 0
  bytesRead = 0
  private buf = Buffer.alloc(0)
  private bufStart = 0

  constructor(
    private readonly source: GgufSource,
    private readonly limit: number,
    private readonly chunk: number
  ) {}

  /** Refuses moving `n` bytes on from here. */
  check(n: number): void {
    if (!Number.isSafeInteger(n) || n < 0 || this.pos + n > this.limit) throw new Stop('pastLimit', 'headerBytes')
    if (this.pos + n > this.source.size) throw new Stop('truncated')
  }

  has(n: number): boolean {
    return this.pos >= this.bufStart && this.pos + n <= this.bufStart + this.buf.length
  }

  private async fill(n: number): Promise<void> {
    this.check(n)
    const size = Math.min(Math.max(n, this.chunk), this.limit - this.pos, this.source.size - this.pos)
    const buffer = Buffer.allocUnsafe(size)
    let got = 0
    while (got < size) {
      const { bytesRead } = await this.source.read(buffer, got, size - got, this.pos + got)
      if (bytesRead === 0) break
      got += bytesRead
    }
    this.bytesRead += got
    if (got < n) throw new Stop('truncated')
    this.buf = buffer.subarray(0, got)
    this.bufStart = this.pos
  }

  /** The next `n` bytes, from the buffer: call only after `has(n)` or `ensure(n)`. */
  takeBuffered(n: number): Buffer {
    const offset = this.pos - this.bufStart
    this.pos += n
    return this.buf.subarray(offset, offset + n)
  }

  async ensure(n: number): Promise<void> {
    if (!this.has(n)) await this.fill(n)
  }

  async take(n: number): Promise<Buffer> {
    await this.ensure(n)
    return this.takeBuffered(n)
  }

  /** Moves past `n` bytes without reading what the buffer does not already hold. */
  skip(n: number): void {
    this.check(n)
    this.pos += n
  }

  async u32(): Promise<number> {
    return (this.has(4) ? this.takeBuffered(4) : await this.take(4)).readUInt32LE(0)
  }

  /** A u64 count or length; one past 2^53 is past any limit. */
  async count(): Promise<number> {
    const value = (this.has(8) ? this.takeBuffered(8) : await this.take(8)).readBigUInt64LE(0)
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Stop('pastLimit', 'headerBytes')
    return Number(value)
  }
}

function valueType(id: number): GgufValueType {
  const type = GGUF_VALUE_TYPES[id]
  if (type === undefined) throw new Stop('malformed')
  return type
}

function readNumber(buffer: Buffer, type: GgufNumberType): number {
  switch (type) {
    case 'u8':
      return buffer.readUInt8(0)
    case 'i8':
      return buffer.readInt8(0)
    case 'u16':
      return buffer.readUInt16LE(0)
    case 'i16':
      return buffer.readInt16LE(0)
    case 'u32':
      return buffer.readUInt32LE(0)
    case 'i32':
      return buffer.readInt32LE(0)
    case 'f32':
      return buffer.readFloatLE(0)
    case 'u64':
      return Number(buffer.readBigUInt64LE(0))
    case 'i64':
      return Number(buffer.readBigInt64LE(0))
    case 'f64':
      return buffer.readDoubleLE(0)
  }
}

async function readScalar(cursor: Cursor, type: GgufFixedType): Promise<number | boolean> {
  const size = SCALAR_BYTES[type]
  const buffer = cursor.has(size) ? cursor.takeBuffered(size) : await cursor.take(size)
  if (type === 'bool') return buffer.readUInt8(0) !== 0
  return readNumber(buffer, type)
}

/** A string: its text when it is at most `keep` bytes, else skipped unread. */
async function readString(cursor: Cursor, keep: number): Promise<{ value: string | null; byteLength: number }> {
  const byteLength = await cursor.count()
  if (byteLength > keep) {
    cursor.skip(byteLength)
    return { value: null, byteLength }
  }
  const bytes = await cursor.take(byteLength)
  return { value: bytes.toString('utf8'), byteLength }
}

async function readArray(cursor: Cursor, limits: GgufReadLimits): Promise<GgufValue> {
  const elementType = valueType(await cursor.u32())
  // llama.cpp's reader refuses an array of arrays; so does this one, rather than descend.
  if (elementType === 'array') throw new Stop('malformed')
  const count = await cursor.count()
  const elementBytes = elementType === 'string' ? 8 : SCALAR_BYTES[elementType]
  // Every element takes at least this much: a count the bytes left cannot hold is refused before any loop.
  cursor.check(count * elementBytes)
  const keep = count <= limits.maxKeptArrayCount
  if (!keep && elementType !== 'string') {
    cursor.skip(count * elementBytes)
    return { kind: 'array', elementType, count, values: null }
  }
  const values: GgufScalar[] = []
  for (let index = 0; index < count; index += 1) {
    if (elementType === 'string') {
      const length = await cursor.count()
      if (keep && length <= limits.maxStringBytes) values.push((await cursor.take(length)).toString('utf8'))
      else cursor.skip(length)
    } else values.push(await readScalar(cursor, elementType))
  }
  return { kind: 'array', elementType, count, values: keep && values.length === count ? values : null }
}

async function readValue(cursor: Cursor, type: GgufValueType, limits: GgufReadLimits): Promise<GgufValue> {
  if (type === 'array') return readArray(cursor, limits)
  if (type === 'string') return { kind: 'string', ...(await readString(cursor, limits.maxStringBytes)) }
  const value = await readScalar(cursor, type)
  if (typeof value === 'boolean') return { kind: 'bool', value }
  return { kind: 'number', type: type as GgufNumberType, value }
}

async function readHeader(cursor: Cursor, fileSize: number, limits: GgufReadLimits): Promise<GgufHeaderResult> {
  const magic = (await cursor.take(4).catch((error: unknown) => {
    if (error instanceof Stop && error.refusal === 'truncated') throw new Stop('notGguf')
    throw error
  })).toString('latin1')
  if (magic !== 'GGUF') throw new Stop('notGguf')
  const version = await cursor.u32()
  if (!SUPPORTED_VERSIONS.has(version)) throw new Stop('unsupportedVersion', undefined, version)
  const tensorCount = await cursor.count()
  const keyCount = await cursor.count()
  if (keyCount > limits.maxKeyCount) throw new Stop('pastLimit', 'keyCount')
  const metadata = new Map<string, GgufValue>()
  for (let index = 0; index < keyCount; index += 1) {
    const keyLength = await cursor.count()
    if (keyLength > limits.maxKeyBytes) throw new Stop('malformed', 'keyBytes')
    const key = (await cursor.take(keyLength)).toString('utf8')
    if (metadata.has(key)) throw new Stop('malformed')
    const type = valueType(await cursor.u32())
    metadata.set(key, await readValue(cursor, type, limits))
  }
  return {
    ok: true,
    header: { version, tensorCount, metadata, metadataEnd: cursor.pos, fileSize },
    bytesRead: cursor.bytesRead
  }
}

/**
 * Reads a header from `source`: a typed header, or a typed refusal of the file. What `source.read` throws (a dropped
 * connection, a cancel) is thrown on as it is: it says nothing of the file.
 */
export async function readGgufHeaderFrom(source: GgufSource, limits: GgufReadLimits = GGUF_READ_LIMITS): Promise<GgufHeaderResult> {
  const cursor = new Cursor(source, limits.maxHeaderBytes, Math.max(1, limits.chunkBytes))
  try {
    return await readHeader(cursor, source.size, limits)
  } catch (error) {
    if (!(error instanceof Stop)) throw error
    return {
      ok: false,
      refusal: error.refusal,
      ...(error.limit === undefined ? {} : { limit: error.limit }),
      ...(error.version === undefined ? {} : { version: error.version }),
      bytesRead: cursor.bytesRead
    }
  }
}

/**
 * Reads the header of the GGUF file at `path`: a typed header, or a typed refusal. Opens the file read only and
 * closes it; never throws, never writes, never runs anything.
 */
export async function readGgufHeader(path: string, limits: GgufReadLimits = GGUF_READ_LIMITS): Promise<GgufHeaderResult> {
  let handle: FileHandle
  try {
    handle = await open(path, 'r')
  } catch {
    return { ok: false, refusal: 'unreadable', bytesRead: 0 }
  }
  let bytesRead = 0
  try {
    const stats = await handle.stat()
    if (!stats.isFile()) return { ok: false, refusal: 'notAFile', bytesRead: 0 }
    return await readGgufHeaderFrom(
      {
        size: stats.size,
        read: async (buffer, offset, length, position) => {
          const got = await handle.read(buffer, offset, length, position)
          bytesRead += got.bytesRead
          return got
        }
      },
      limits
    )
  } catch {
    return { ok: false, refusal: 'unreadable', bytesRead }
  } finally {
    await handle.close().catch(() => undefined)
  }
}
